"""
Backtest Engine for Trading Signal Validation

Performs forward validation of historical trading signals by measuring
actual price changes at T+7 and T+30 trading days after signal generation.

Since Yahoo Finance doesn't provide historical analyst recommendations,
traditional backtesting is impossible. Instead, we use the signal_log.jsonl
accumulated since Jan 14, 2026 to measure how well signals predicted
actual price movements.
"""

import json
import logging
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from trade_modules.committee_backtester import _round_trip_cost_pct
from trade_modules.fx_sizing import currency_for_ticker
from trade_modules.price_service import REGION_BENCHMARKS

logger = logging.getLogger(__name__)

# Paths
SIGNAL_LOG_PATH = Path(__file__).parent.parent / "yahoofinance" / "output" / "signal_log.jsonl"
OUTPUT_DIR = Path(__file__).parent.parent / "yahoofinance" / "output"
CACHE_PATH = OUTPUT_DIR / ".backtest_price_cache.parquet"
CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"

# Regex for test tickers to exclude
TEST_TICKER_RE = re.compile(r"^(STOCK\d+|BUY\d+|SELL\d+|HOLD\d+|WEAK\d*)$")

# Valid signals for analysis
VALID_SIGNALS = {"B", "S", "H"}

# A signal cell is only "proven" with at least this many observations.
# Mirrors the existing low_sample threshold (n<30); prevents tiny cells
# (e.g. a 10-obs T+90 cell) from being flagged proven on CI width alone.
MIN_PROVEN_OBSERVATIONS = 30

# CIO Phase 2: EUR-base FX pairs (XXX per 1 EUR) for EUR-denominated alpha.
_CCY_TO_EUR_PAIR = {
    "USD": "EURUSD=X",
    "JPY": "EURJPY=X",
    "HKD": "EURHKD=X",
    "GBP": "EURGBP=X",
    "CHF": "EURCHF=X",
    "AUD": "EURAUD=X",
    "CAD": "EURCAD=X",
    "SEK": "EURSEK=X",
    "NOK": "EURNOK=X",
    "KRW": "EURKRW=X",
    "CNY": "EURCNY=X",
}


def _region_for_ticker(ticker: str) -> str:
    """Map a ticker suffix to a region key for benchmark selection."""
    if ticker.endswith(".L"):
        return "uk"
    if ticker.endswith(".HK"):
        return "hk"
    eu_suffixes = (
        ".DE",
        ".PA",
        ".AS",
        ".MI",
        ".MC",
        ".CO",
        ".ST",
        ".OL",
        ".HE",
        ".BR",
        ".NV",
        ".TA",
    )
    if any(ticker.endswith(s) for s in eu_suffixes):
        return "eu"
    return "us"


def _suggested_holding_horizon(track: str | None) -> int:
    """Track-based fallback holding period in days (7/30/45/90 system).

    Used only when a backtested signal pre-dates per-signal SIGNAL_HORIZON
    logging. Cannot do the fast-momentum (7d) split here — no 52W row context
    — so momentum falls back to the standard 30d bucket. Prefer the logged
    per-signal ``suggested_horizon_days`` over this (see call site).
    """
    horizons = {
        "momentum": 30,
        "value": 90,
        "value+momentum": 45,
    }
    return horizons.get(track or "", 30)


class BacktestEngine:
    """
    Forward-validates trading signals against actual price movements.

    Pipeline:
    1. Load signals from signal_log.jsonl
    2. Fetch historical price data via yfinance
    3. Backfill missing signal prices
    4. Calculate returns at T+7 and T+30
    5. Compute statistics by signal/tier/region
    6. Output results to console and CSV
    """

    def __init__(
        self,
        signal_log_path: Path | None = None,
        output_dir: Path | None = None,
        cache_path: Path | None = None,
        horizons: list[int] | None = None,
    ):
        self.signal_log_path = signal_log_path or SIGNAL_LOG_PATH
        self.output_dir = output_dir or OUTPUT_DIR
        self.cache_path = cache_path or CACHE_PATH
        self.horizons = horizons or [7, 30, 60, 90, 180, 250]

    def run(self) -> None:
        """Execute the full backtest pipeline."""
        print("\n=== BACKTEST: Forward Validation of Trading Signals ===\n")

        # Step 1: Load signals
        signals_df = self.load_signals()
        if signals_df.empty:
            print("No signals found to backtest.")
            return
        print(f"Loaded {len(signals_df)} unique signal-date pairs")

        # Step 2: Fetch price data (always include SPY + regional benchmarks)
        tickers = signals_df["ticker"].unique().tolist()
        if "SPY" not in tickers:
            tickers.append("SPY")
        for bm_ticker in REGION_BENCHMARKS.values():
            if bm_ticker not in tickers:
                tickers.append(bm_ticker)
        min_date = signals_df["date"].min() - timedelta(days=5)
        max_date = datetime.now().date()
        print(f"Fetching price history for {len(tickers)} tickers...")
        price_data, spy_data = self.fetch_price_history(tickers, min_date, max_date)
        _ccys = {currency_for_ticker(t) for t in signals_df["ticker"].unique()}
        fx_data = self.fetch_fx_history(_ccys, min_date, max_date)
        print(f"Price data: {len(price_data.columns)} tickers, {len(price_data)} trading days")
        if spy_data.empty:
            print("  WARNING: SPY data unavailable — alpha will not be computed")
        else:
            print(f"  SPY data: {len(spy_data)} trading days")

        # Step 3: Backfill missing signal prices
        signals_df = self.backfill_signal_prices(signals_df, price_data)
        has_price = signals_df["price_at_signal"].notna().sum()
        print(f"Signals with price data: {has_price}/{len(signals_df)}")

        # Step 4: Calculate returns for each horizon
        all_results = []
        for horizon in self.horizons:
            print(f"\nCalculating T+{horizon} returns...")
            results = self.calculate_returns(
                signals_df, price_data, spy_data, horizon, fx_data=fx_data
            )
            if not results.empty:
                results["horizon"] = horizon
                all_results.append(results)
                print(f"  {len(results)} signals with T+{horizon} data")

        if not all_results:
            print("No return data could be calculated.")
            return

        results_df = pd.concat(all_results, ignore_index=True)

        # Step 5: Calculate statistics
        stats = self.calculate_statistics(results_df)

        # Step 6: Output
        self.print_summary(stats)
        self.save_results(results_df, stats)

    def load_signals(self) -> pd.DataFrame:
        """
        Load and deduplicate signals from JSONL log.

        Returns:
            DataFrame with columns: ticker, signal, timestamp, date,
            price_at_signal, tier, region, upside, buy_percentage,
            exret, sell_triggers, and additional metrics.
        """
        if not self.signal_log_path.exists():
            logger.warning(f"Signal log not found: {self.signal_log_path}")
            return pd.DataFrame()

        records = []
        with open(self.signal_log_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                ticker = data.get("ticker", "")
                signal = data.get("signal", "")

                # Filter test tickers
                if TEST_TICKER_RE.match(ticker):
                    continue

                # Only keep B/S/H signals
                if signal not in VALID_SIGNALS:
                    continue

                records.append(data)

        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["date"] = df["timestamp"].dt.date

        # Deduplicate: keep latest signal per ticker per calendar date
        df = df.sort_values("timestamp")
        df = df.drop_duplicates(subset=["ticker", "date"], keep="last")

        return df.reset_index(drop=True)

    def fetch_price_history(
        self,
        tickers: list[str],
        start_date,
        end_date,
        batch_size: int = 500,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Fetch historical closing prices.

        Delegates to PriceService if available, falls back to direct yfinance.
        """
        try:
            from trade_modules.price_service import PriceService

            svc = PriceService()
            price_data = svc.get_prices(
                tickers,
                str(start_date),
                str(end_date),
                include_benchmark=True,
            )
            spy_data = (
                price_data["SPY"].dropna()
                if "SPY" in price_data.columns
                else pd.Series(dtype=float)
            )
            return price_data, spy_data
        except Exception as e:
            logger.info("PriceService unavailable (%s), using direct yfinance", e)
            return self._fetch_price_history_legacy(tickers, start_date, end_date, batch_size)

    def _fetch_price_history_legacy(
        self,
        tickers: list[str],
        start_date,
        end_date,
        batch_size: int = 500,
        cache: bool = True,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Legacy price fetching via direct yfinance calls.

        When ``cache`` is False, both the cache read and the cache write are
        skipped — used for FX-pair fetches so EUR=X symbols never pollute the
        shared equity price cache.
        """
        import yfinance as yf

        # Load cache if available
        cached_df = pd.DataFrame()
        if cache and self.cache_path.exists():
            try:
                cached_df = pd.read_parquet(self.cache_path)
                logger.info(f"Loaded price cache: {cached_df.shape}")
            except Exception as e:
                logger.debug(f"Cache load failed: {e}")

        # Determine which tickers need fetching
        if not cached_df.empty:
            cached_tickers = set(cached_df.columns)
            missing_tickers = [t for t in tickers if t not in cached_tickers]
        else:
            missing_tickers = list(tickers)

        # Fetch missing tickers in batches
        new_frames = []
        if missing_tickers:
            for i in range(0, len(missing_tickers), batch_size):
                batch = missing_tickers[i : i + batch_size]
                try:
                    data = yf.download(
                        batch,
                        start=str(start_date),
                        end=str(end_date),
                        group_by="ticker",
                        threads=True,
                        progress=False,
                        auto_adjust=True,
                    )
                    if data.empty:
                        continue

                    # Extract Close prices
                    if len(batch) == 1:
                        # Single ticker: data has simple columns
                        close = data[["Close"]].rename(columns={"Close": batch[0]})
                    else:
                        # Multi-ticker: MultiIndex columns
                        close = (
                            data.xs("Close", axis=1, level=1)
                            if isinstance(data.columns, pd.MultiIndex)
                            else data[["Close"]]
                        )
                    new_frames.append(close)
                except Exception as e:
                    logger.warning(f"Failed to fetch batch {i}-{i + len(batch)}: {e}")

        # Merge with cache
        all_frames = []
        if not cached_df.empty:
            all_frames.append(cached_df)
        all_frames.extend(new_frames)

        if all_frames:
            price_data = pd.concat(all_frames, axis=1)
            # Remove duplicate columns
            price_data = price_data.loc[:, ~price_data.columns.duplicated()]
        else:
            price_data = pd.DataFrame()

        # Save updated cache
        if cache and not price_data.empty and new_frames:
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                price_data.to_parquet(self.cache_path)
                logger.info(f"Saved price cache: {price_data.shape}")
            except Exception as e:
                logger.debug(f"Cache save failed: {e}")

        # Extract SPY from batch data (SPY is now always included in tickers)
        spy_data = pd.Series(dtype=float)
        if "SPY" in price_data.columns:
            spy_data = price_data["SPY"].dropna()
        else:
            try:
                spy_raw = yf.download(
                    "SPY",
                    start=str(start_date),
                    end=str(end_date),
                    progress=False,
                    auto_adjust=True,
                )
                if not spy_raw.empty:
                    close_col = spy_raw.get("Close")
                    if close_col is not None:
                        spy_data = (
                            close_col.squeeze() if hasattr(close_col, "squeeze") else close_col
                        )
                    else:
                        spy_data = spy_raw.iloc[:, 0]
            except Exception as e:
                logger.warning(f"Failed to fetch SPY benchmark: {e}")

        # Ensure index is DatetimeIndex
        if not isinstance(price_data.index, pd.DatetimeIndex):
            price_data.index = pd.to_datetime(price_data.index)
        if not isinstance(spy_data.index, pd.DatetimeIndex):
            spy_data.index = pd.to_datetime(spy_data.index)

        return price_data, spy_data

    def fetch_fx_history(self, currencies, start_date, end_date) -> dict[str, pd.Series]:
        """{currency: EUR-base daily FX Series}; missing pairs omitted. Always
        includes USD (SPY is USD). Best-effort — never raises into the backtest."""
        wanted = {c for c in currencies if c in _CCY_TO_EUR_PAIR}
        wanted.add("USD")
        pairs = {c: _CCY_TO_EUR_PAIR[c] for c in wanted}
        try:
            fx_df, _ = self._fetch_price_history_legacy(
                list(pairs.values()), start_date, end_date, cache=False
            )
        except Exception as exc:
            logger.warning("FX fetch failed: %s", exc)
            return {}
        out: dict[str, pd.Series] = {}
        for ccy, sym in pairs.items():
            cols = getattr(fx_df, "columns", [])
            if sym in cols:
                s = fx_df[sym].dropna()
                if not s.empty:
                    out[ccy] = s
        return out

    def backfill_signal_prices(
        self, signals_df: pd.DataFrame, price_data: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Fill missing price_at_signal from historical price data.

        For signals where price_at_signal is null, looks up the close price
        on the signal date (or nearest prior trading day).
        """
        df = signals_df.copy()
        mask = df["price_at_signal"].isna()

        if not mask.any() or price_data.empty:
            return df

        for idx in df[mask].index:
            ticker = df.at[idx, "ticker"]
            signal_date = pd.Timestamp(df.at[idx, "date"])

            if ticker not in price_data.columns:
                continue

            ticker_prices = price_data[ticker].dropna()
            if ticker_prices.empty:
                continue

            # Find nearest trading day on or before signal date
            valid = ticker_prices.index[ticker_prices.index <= signal_date]
            if len(valid) > 0:
                df.at[idx, "price_at_signal"] = float(ticker_prices.loc[valid[-1]])

        return df

    @staticmethod
    def _trailing_beta(
        ticker_prices, spy_data, signal_date, lookback: int = 120, min_obs: int = 30
    ) -> float:
        """cov/var beta from daily returns over the lookback window ending at signal_date."""
        if (
            spy_data is None
            or getattr(spy_data, "empty", True)
            or ticker_prices is None
            or ticker_prices.empty
        ):
            return float("nan")
        if not isinstance(spy_data.index, pd.DatetimeIndex) or not isinstance(
            ticker_prices.index, pd.DatetimeIndex
        ):
            return float("nan")
        s = ticker_prices[ticker_prices.index <= signal_date].tail(lookback + 1)
        m = spy_data[spy_data.index <= signal_date].tail(lookback + 1)
        sr = s.pct_change().dropna()
        mr = m.pct_change().dropna()
        idx = sr.index.intersection(mr.index)
        if len(idx) < min_obs:
            return float("nan")
        sr, mr = sr.loc[idx], mr.loc[idx]
        var = float(mr.var())
        if var <= 0 or np.isnan(var):
            return float("nan")
        return float(sr.cov(mr) / var)

    def calculate_returns(
        self,
        signals_df: pd.DataFrame,
        price_data: pd.DataFrame,
        spy_data: pd.Series,
        horizon: int,
        fx_data: dict[str, pd.Series] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate actual returns at T+horizon trading days for each signal.

        Uses index-based offset (trading days) not calendar days.
        """
        results = []
        unresolvable: list[dict[str, Any]] = []

        for _, row in signals_df.iterrows():
            ticker = row["ticker"]
            signal_price = row.get("price_at_signal")

            # Guard against non-scalar values (e.g. dict from malformed log entries)
            if not isinstance(signal_price, (int, float)):
                unresolvable.append(
                    {
                        "ticker": ticker,
                        "signal": row.get("signal"),
                        "date": row.get("date"),
                        "reason": "no_price_data",
                    }
                )
                continue
            if pd.isna(signal_price) or signal_price <= 0:
                unresolvable.append(
                    {
                        "ticker": ticker,
                        "signal": row.get("signal"),
                        "date": row.get("date"),
                        "reason": "no_price_data",
                    }
                )
                continue

            if ticker not in price_data.columns:
                unresolvable.append(
                    {
                        "ticker": ticker,
                        "signal": row.get("signal"),
                        "date": row.get("date"),
                        "reason": "no_price_data",
                    }
                )
                continue

            signal_date = pd.Timestamp(row["date"])
            ticker_prices = price_data[ticker].dropna()

            # Find signal date position in trading calendar
            valid_dates = ticker_prices.index[ticker_prices.index >= signal_date]
            if len(valid_dates) <= horizon:
                continue  # Not enough future data

            future_date = valid_dates[horizon]
            future_price = float(ticker_prices.loc[future_date])
            stock_return = (future_price - signal_price) / signal_price * 100

            # SPY benchmark
            spy_return = np.nan
            alpha = np.nan
            if not spy_data.empty:
                spy_valid = spy_data.index[spy_data.index >= signal_date]
                if len(spy_valid) > horizon:
                    spy_at_signal_date = spy_valid[0]
                    spy_future_date = spy_valid[horizon]
                    spy_at_signal = float(spy_data.loc[spy_at_signal_date])
                    spy_future = float(spy_data.loc[spy_future_date])
                    if spy_at_signal > 0:
                        spy_return = (spy_future - spy_at_signal) / spy_at_signal * 100
                        alpha = stock_return - spy_return

            # Regional benchmark alpha
            region_key = _region_for_ticker(ticker)
            regional_benchmark = REGION_BENCHMARKS.get(region_key, "SPY")
            regional_benchmark_return = np.nan
            regional_alpha = np.nan
            if regional_benchmark in price_data.columns:
                rb_prices = price_data[regional_benchmark].dropna()
                if not rb_prices.empty:
                    rb_valid = rb_prices.index[rb_prices.index >= signal_date]
                    if len(rb_valid) > horizon:
                        rb_at_signal_date = rb_valid[0]
                        rb_future_date = rb_valid[horizon]
                        rb_at_signal = float(rb_prices.loc[rb_at_signal_date])
                        rb_future = float(rb_prices.loc[rb_future_date])
                        if rb_at_signal > 0:
                            regional_benchmark_return = (
                                (rb_future - rb_at_signal) / rb_at_signal * 100
                            )
                            regional_alpha = stock_return - regional_benchmark_return

            beta = self._trailing_beta(ticker_prices, spy_data, signal_date)

            def _fx_factor(ccy):
                if ccy == "EUR":
                    return 1.0
                if not fx_data:
                    return None
                fx = fx_data.get(ccy)
                if fx is None:
                    return None
                try:
                    s_idx = fx.index[fx.index >= signal_date]
                    f_idx = fx.index[fx.index >= future_date]
                    if len(s_idx) == 0 or len(f_idx) == 0:
                        return None
                    fx_s = float(fx.loc[s_idx[0]])
                    fx_f = float(fx.loc[f_idx[0]])
                    return (fx_s / fx_f) if (fx_s > 0 and fx_f > 0) else None
                except (IndexError, KeyError):
                    return None

            stock_return_eur = spy_return_eur = alpha_eur = beta_adj_alpha_eur = np.nan
            _sfx = _fx_factor(currency_for_ticker(ticker))
            _mfx = _fx_factor("USD")
            if _sfx is not None:
                stock_return_eur = ((1 + stock_return / 100.0) * _sfx - 1) * 100.0
            if _mfx is not None and not np.isnan(spy_return):
                spy_return_eur = ((1 + spy_return / 100.0) * _mfx - 1) * 100.0
            if not np.isnan(stock_return_eur) and not np.isnan(spy_return_eur):
                alpha_eur = stock_return_eur - spy_return_eur
                if not np.isnan(beta):
                    # NOTE: beta is estimated in USD daily returns but applied to EUR-
                    # converted returns (FX-beta drift ignored) — acceptable for this
                    # measurement overlay, not a strict EUR-CAPM.
                    beta_adj_alpha_eur = stock_return_eur - beta * spy_return_eur

            # Net-of-cost alpha: deduct eToro tier-based round-trip cost
            tier = row.get("tier") or "MID"
            is_crypto = ticker.endswith("-USD")
            round_trip_cost = _round_trip_cost_pct(
                tier=tier,
                holding_days=horizon,
                is_crypto=is_crypto,
            )
            net_alpha = alpha - round_trip_cost if not np.isnan(alpha) else np.nan

            results.append(
                {
                    "ticker": ticker,
                    "signal": row["signal"],
                    "signal_date": row["date"],
                    "tier": row.get("tier"),
                    "region": row.get("region"),
                    "price_at_signal": signal_price,
                    "future_price": future_price,
                    "stock_return": stock_return,
                    "spy_return": spy_return,
                    "alpha": alpha,
                    "net_alpha": net_alpha,
                    "round_trip_cost": round_trip_cost,
                    "beta": beta,
                    "stock_return_eur": stock_return_eur,
                    "spy_return_eur": spy_return_eur,
                    "alpha_eur": alpha_eur,
                    "beta_adj_alpha_eur": beta_adj_alpha_eur,
                    "regional_benchmark": regional_benchmark,
                    "regional_benchmark_return": regional_benchmark_return,
                    "regional_alpha": regional_alpha,
                    "suggested_horizon_days": row.get("suggested_horizon_days")
                    or _suggested_holding_horizon(row.get("track")),
                }
            )

        result_df = pd.DataFrame(results)
        result_df.attrs["unresolvable_tickers"] = unresolvable
        return result_df

    def calculate_statistics(self, results_df: pd.DataFrame) -> dict[str, Any]:
        """
        Compute aggregate statistics from backtest results.

        Groups by signal type, tier, region, and cross-tabs.
        """
        stats: dict[str, Any] = {}

        for horizon in results_df["horizon"].unique():
            hdf = results_df[results_df["horizon"] == horizon]
            h_key = f"t{horizon}"
            stats[h_key] = {}

            # By signal type
            stats[h_key]["by_signal"] = self._group_stats(hdf, "signal")

            # By tier
            stats[h_key]["by_tier"] = self._group_stats(hdf, "tier")

            # By region
            stats[h_key]["by_region"] = self._group_stats(hdf, "region")

            # Cross-tab: signal x tier
            cross = {}
            for (sig, tier), gdf in hdf.groupby(["signal", "tier"]):
                if pd.isna(tier):
                    continue
                key = f"{tier}_{sig}"
                cross[key] = self._compute_group_stats(gdf, sig)
            stats[h_key]["signal_x_tier"] = cross

        return stats

    def _group_stats(self, df: pd.DataFrame, group_col: str) -> dict[str, Any]:
        """Compute stats grouped by a column."""
        result = {}
        for group_val, gdf in df.groupby(group_col):
            if pd.isna(group_val):
                continue
            signal = gdf["signal"].mode().iloc[0] if group_col != "signal" else group_val
            result[str(group_val)] = self._compute_group_stats(gdf, signal)
        return result

    @staticmethod
    def _compute_group_stats(gdf: pd.DataFrame, signal_type: str) -> dict[str, Any]:
        """Compute hit rate, mean/median return, avg alpha, CIs for a group."""
        from trade_modules.backtest_stats import block_bootstrap_ci, bootstrap_ci, hit_rate_ci

        n = len(gdf)
        returns = gdf["stock_return"].dropna()
        alphas = gdf["alpha"].dropna()
        net_alphas = gdf["net_alpha"].dropna() if "net_alpha" in gdf else pd.Series(dtype=float)
        betas = gdf["beta"].dropna() if "beta" in gdf else pd.Series(dtype=float)
        alphas_eur = gdf["alpha_eur"].dropna() if "alpha_eur" in gdf else pd.Series(dtype=float)
        baa_eur = (
            gdf["beta_adj_alpha_eur"].dropna()
            if "beta_adj_alpha_eur" in gdf
            else pd.Series(dtype=float)
        )

        if signal_type == "B":
            hits_arr = (returns > 0).astype(int).values
        elif signal_type == "S":
            hits_arr = (returns < 0).astype(int).values
        else:  # H
            hits_arr = (returns.abs() < 5).astype(int).values

        # Determine horizon from group data (if available) for block bootstrap
        _horizon = int(gdf["horizon"].iloc[0]) if "horizon" in gdf.columns else 0

        if _horizon >= 30 and len(hits_arr) >= _horizon:
            # Block bootstrap: use contiguous blocks to respect autocorrelation
            # in overlapping forward windows.  block_size = min(horizon, n//3)
            # so we always have at least 3 blocks.
            _blk = min(_horizon, len(hits_arr) // 3)
            ci_lo, ci_hi = block_bootstrap_ci(
                hits_arr,
                block_size=_blk,
                stat_fn=lambda x: np.mean(x) * 100,
            )
            hit_rate_val = float(np.mean(hits_arr)) * 100
        else:
            hit_rate_val, ci_lo, ci_hi = hit_rate_ci(hits_arr)

        # Alpha-based hit rate
        n_alpha = len(alphas)
        if n_alpha > 0:
            if signal_type == "B":
                alpha_hits_arr = (alphas > 0).astype(int).values
            elif signal_type == "S":
                alpha_hits_arr = (alphas < 0).astype(int).values
            else:
                alpha_hits_arr = (alphas.abs() < 2).astype(int).values
            alpha_hr, alpha_ci_lo, alpha_ci_hi = hit_rate_ci(alpha_hits_arr)
        else:
            alpha_hr = None
            alpha_ci_lo = None
            alpha_ci_hi = None

        # Net-alpha (after eToro transaction costs) hit rate
        n_net_alpha = len(net_alphas)
        if n_net_alpha > 0:
            if signal_type == "B":
                net_alpha_hits_arr = (net_alphas > 0).astype(int).values
            elif signal_type == "S":
                net_alpha_hits_arr = (net_alphas < 0).astype(int).values
            else:
                net_alpha_hits_arr = (net_alphas.abs() < 2).astype(int).values
            net_alpha_hr, net_alpha_ci_lo, net_alpha_ci_hi = hit_rate_ci(net_alpha_hits_arr)
        else:
            net_alpha_hr = None
            net_alpha_ci_lo = None
            net_alpha_ci_hi = None

        # Return CI (block bootstrap for overlapping horizons)
        if len(returns) > 0 and _horizon >= 30 and len(returns) >= _horizon:
            _ret_blk = min(_horizon, len(returns) // 3)
            ret_ci_lo, ret_ci_hi = block_bootstrap_ci(
                returns.values, block_size=_ret_blk, stat_fn=np.mean
            )
        elif len(returns) > 0:
            ret_ci_lo, ret_ci_hi = bootstrap_ci(returns.values, stat_fn=np.mean)
        else:
            ret_ci_lo, ret_ci_hi = (np.nan, np.nan)

        # Proven signal: enough observations AND hit-rate CI doesn't span 50%.
        proven = n >= MIN_PROVEN_OBSERVATIONS
        if proven and not np.isnan(ci_lo) and not np.isnan(ci_hi):
            proven = not (ci_lo < 50 < ci_hi)
        elif np.isnan(ci_lo) or np.isnan(ci_hi):
            proven = False

        return {
            "count": n,
            "hit_rate": round(hit_rate_val, 1) if not np.isnan(hit_rate_val) else 0,
            "hit_rate_ci_lo": round(ci_lo, 1) if not np.isnan(ci_lo) else None,
            "hit_rate_ci_hi": round(ci_hi, 1) if not np.isnan(ci_hi) else None,
            "alpha_hit_rate": round(alpha_hr, 1)
            if alpha_hr is not None and not np.isnan(alpha_hr)
            else None,
            "alpha_hit_rate_ci_lo": round(alpha_ci_lo, 1)
            if alpha_ci_lo is not None and not np.isnan(alpha_ci_lo)
            else None,
            "alpha_hit_rate_ci_hi": round(alpha_ci_hi, 1)
            if alpha_ci_hi is not None and not np.isnan(alpha_ci_hi)
            else None,
            "mean_return": round(returns.mean(), 2) if len(returns) > 0 else None,
            "mean_return_ci_lo": round(ret_ci_lo, 2) if not np.isnan(ret_ci_lo) else None,
            "mean_return_ci_hi": round(ret_ci_hi, 2) if not np.isnan(ret_ci_hi) else None,
            "median_return": round(returns.median(), 2) if len(returns) > 0 else None,
            "avg_alpha": round(alphas.mean(), 2) if len(alphas) > 0 else None,
            "net_avg_alpha": round(net_alphas.mean(), 2) if len(net_alphas) > 0 else None,
            "net_alpha_hit_rate": round(net_alpha_hr, 1)
            if net_alpha_hr is not None and not np.isnan(net_alpha_hr)
            else None,
            "net_alpha_hit_rate_ci_lo": round(net_alpha_ci_lo, 1)
            if net_alpha_ci_lo is not None and not np.isnan(net_alpha_ci_lo)
            else None,
            "net_alpha_hit_rate_ci_hi": round(net_alpha_ci_hi, 1)
            if net_alpha_ci_hi is not None and not np.isnan(net_alpha_ci_hi)
            else None,
            "avg_beta": round(betas.mean(), 2) if len(betas) > 0 else None,
            "avg_alpha_eur": round(alphas_eur.mean(), 2) if len(alphas_eur) > 0 else None,
            "avg_beta_adj_alpha_eur": round(baa_eur.mean(), 2) if len(baa_eur) > 0 else None,
            "low_sample": n < 30,
            "proven_signal": proven,
        }

    def print_summary(self, stats: dict[str, Any]) -> None:
        """Print formatted summary to console."""
        signal_names = {"B": "BUY", "S": "SELL", "H": "HOLD"}

        for h_key in sorted(stats.keys()):
            h_stats = stats[h_key]
            print("\n" + "=" * 60)
            print(f"  {h_key.upper()} PERFORMANCE SUMMARY")
            print("=" * 60)

            # By signal type
            print(
                f"\n{'Signal':<8} {'Count':>7} {'Hit Rate':>10} {'α Hit Rate':>11} {'Mean Ret':>10} {'Med Ret':>10} {'Avg Alpha':>11}"
            )
            print("-" * 70)
            for sig in ["B", "S", "H"]:
                s = h_stats["by_signal"].get(sig, {})
                if not s:
                    continue
                name = signal_names.get(sig, sig)
                flag = "*" if s.get("low_sample") else ""
                mr = f"{s['mean_return']:.2f}%" if s.get("mean_return") is not None else "N/A"
                mdr = f"{s['median_return']:.2f}%" if s.get("median_return") is not None else "N/A"
                aa = f"{s['avg_alpha']:.2f}%" if s.get("avg_alpha") is not None else "N/A"
                ahr = (
                    f"{s['alpha_hit_rate']:.1f}%" if s.get("alpha_hit_rate") is not None else "N/A"
                )
                print(
                    f"{name:<8} {s['count']:>7} {s['hit_rate']:>9.1f}% {ahr:>10} {mr:>10} {mdr:>10} {aa:>11} {flag}"
                )

            # By tier
            if h_stats.get("by_tier"):
                print(
                    f"\n{'Tier':<8} {'Count':>7} {'Hit Rate':>10} {'α Hit Rate':>11} {'Mean Ret':>10} {'Avg Alpha':>11}"
                )
                print("-" * 60)
                for tier in ["mega", "large", "mid", "small", "micro"]:
                    s = h_stats["by_tier"].get(tier, {})
                    if not s:
                        continue
                    flag = "*" if s.get("low_sample") else ""
                    mr = f"{s['mean_return']:.2f}%" if s.get("mean_return") is not None else "N/A"
                    aa = f"{s['avg_alpha']:.2f}%" if s.get("avg_alpha") is not None else "N/A"
                    ahr = (
                        f"{s['alpha_hit_rate']:.1f}%"
                        if s.get("alpha_hit_rate") is not None
                        else "N/A"
                    )
                    print(
                        f"{tier:<8} {s['count']:>7} {s['hit_rate']:>9.1f}% {ahr:>10} {mr:>10} {aa:>11} {flag}"
                    )

            print("\n  * = low sample size (n < 30)")

    def save_results(self, results_df: pd.DataFrame, stats: dict[str, Any]) -> None:
        """Save detailed results and summary to CSV."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Per-signal detail
        detail_path = self.output_dir / "backtest_results.csv"
        results_df.to_csv(detail_path, index=False)
        print(f"\nDetailed results saved to: {detail_path}")

        # Summary table
        summary_rows = []
        for h_key, h_stats in stats.items():
            for group_type in ["by_signal", "by_tier", "by_region", "signal_x_tier"]:
                for group_val, s in h_stats.get(group_type, {}).items():
                    summary_rows.append(
                        {
                            "horizon": h_key,
                            "group_type": group_type,
                            "group": group_val,
                            **s,
                        }
                    )

        if summary_rows:
            summary_df = pd.DataFrame(summary_rows)
            summary_path = self.output_dir / "backtest_summary.csv"
            summary_df.to_csv(summary_path, index=False)
            print(f"Summary saved to: {summary_path}")


class ThresholdAnalyzer:
    """
    Analyzes metric predictiveness and threshold effectiveness.

    Uses backtest results to evaluate how well each metric predicts
    returns and whether current config.yaml thresholds are optimal.
    """

    def __init__(
        self,
        signal_log_path: Path | None = None,
        config_path: Path | None = None,
        output_dir: Path | None = None,
    ):
        self.signal_log_path = signal_log_path or SIGNAL_LOG_PATH
        self.config_path = config_path or CONFIG_PATH
        self.output_dir = output_dir or OUTPUT_DIR

    def run(self, results_df: pd.DataFrame) -> None:
        """Run threshold analysis on backtest results."""
        print("\n" + "=" * 60)
        print("  THRESHOLD ANALYSIS REPORT")
        print("=" * 60)

        # Load full signal data with metrics for correlation analysis
        signals_df = self._load_signals_with_metrics()
        if signals_df.empty:
            print("No signal data available for threshold analysis.")
            return

        # Merge signals with T+30 results
        t30_results = results_df[results_df["horizon"] == 30].copy()
        if t30_results.empty:
            print("No T+30 results available for threshold analysis.")
            return

        merged = self._merge_signals_with_results(signals_df, t30_results)
        if merged.empty:
            print("No merged data for analysis.")
            return

        print(f"\nAnalyzing {len(merged)} signals with T+30 returns")

        # 4a: Metric predictiveness
        correlations = self.analyze_metric_predictiveness(merged)

        # 4b: Sell trigger effectiveness
        trigger_stats = self.analyze_sell_triggers(merged)

        # 4c: Threshold recommendations
        suggestions = self.suggest_thresholds(merged)

        # 4d: Regime-stratified analysis
        regime_stats = self.analyze_by_regime(merged)

        # 4e: Output
        self._print_report(correlations, trigger_stats, suggestions, regime_stats)
        self._save_report(correlations, trigger_stats, suggestions, regime_stats)

    def _load_signals_with_metrics(self) -> pd.DataFrame:
        """Load signals from JSONL including all metric columns."""
        if not self.signal_log_path.exists():
            return pd.DataFrame()

        records = []
        with open(self.signal_log_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                ticker = data.get("ticker", "")
                signal = data.get("signal", "")

                if TEST_TICKER_RE.match(ticker):
                    continue
                if signal not in VALID_SIGNALS:
                    continue

                records.append(data)

        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["date"] = df["timestamp"].dt.date
        df = df.sort_values("timestamp")
        df = df.drop_duplicates(subset=["ticker", "date"], keep="last")
        return df.reset_index(drop=True)

    @staticmethod
    def _merge_signals_with_results(
        signals_df: pd.DataFrame, results_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Merge signal metrics with calculated returns."""
        # Normalize date columns for merge
        signals_df = signals_df.copy()
        results_df = results_df.copy()
        signals_df["date_str"] = signals_df["date"].astype(str)
        results_df["date_str"] = results_df["signal_date"].astype(str)

        merged = signals_df.merge(
            results_df[["ticker", "date_str", "stock_return", "spy_return", "alpha"]],
            on=["ticker", "date_str"],
            how="inner",
        )
        return merged

    def analyze_metric_predictiveness(self, merged: pd.DataFrame) -> list[dict[str, Any]]:
        """
        Calculate correlation of each metric with T+30 alpha (vs SPY).

        For BUY signals, a positive correlation means the metric
        correctly predicts outperformance vs the benchmark.
        """
        metrics = [
            "upside",
            "buy_percentage",
            "exret",
            "roe",
            "debt_equity",
            "pct_52w_high",
            "pe_forward",
            "pe_trailing",
            "sentiment_score",
        ]

        correlations = []
        buy_df = merged[merged["signal"] == "B"]

        for metric in metrics:
            if metric not in merged.columns:
                continue

            series = buy_df[metric].astype(float, errors="ignore")
            alphas = buy_df["alpha"]

            # Drop NaN pairs
            valid = series.notna() & alphas.notna()
            n = valid.sum()

            if n < 30:
                correlations.append(
                    {
                        "metric": metric,
                        "correlation": None,
                        "coverage": n,
                        "total": len(buy_df),
                        "coverage_pct": round(n / len(buy_df) * 100, 1) if len(buy_df) > 0 else 0,
                        "note": "insufficient data",
                    }
                )
                continue

            try:
                corr = float(series[valid].corr(alphas[valid]))
            except (ValueError, TypeError):
                corr = None

            # Quintile analysis — using alpha
            quintile_stats = []
            if corr is not None and n >= 50:
                try:
                    quantiles = pd.qcut(series[valid], 5, labels=False, duplicates="drop")
                    for q in sorted(quantiles.unique()):
                        q_mask = quantiles == q
                        q_alphas = alphas[valid][q_mask]
                        quintile_stats.append(
                            {
                                "quintile": int(q),
                                "count": int(q_mask.sum()),
                                "mean_alpha": round(float(q_alphas.mean()), 2),
                                "alpha_hit_rate": round(float((q_alphas > 0).mean() * 100), 1),
                            }
                        )
                except (ValueError, TypeError):
                    pass

            strength = "weak"
            if corr is not None:
                abs_corr = abs(corr)
                if abs_corr >= 0.3:
                    strength = "strong"
                elif abs_corr >= 0.15:
                    strength = "moderate"

            correlations.append(
                {
                    "metric": metric,
                    "correlation": round(corr, 3) if corr is not None else None,
                    "strength": strength,
                    "coverage": int(n),
                    "total": len(buy_df),
                    "coverage_pct": round(n / len(buy_df) * 100, 1) if len(buy_df) > 0 else 0,
                    "quintiles": quintile_stats,
                }
            )

        return correlations

    def analyze_sell_triggers(self, merged: pd.DataFrame) -> list[dict[str, Any]]:
        """
        Evaluate effectiveness of each sell trigger type.

        Hit = stock underperformed SPY at T+30 (negative alpha).
        """
        sell_df = merged[merged["signal"] == "S"].copy()
        if sell_df.empty:
            return []

        # Explode sell_triggers column
        if "sell_triggers" not in sell_df.columns:
            return []

        trigger_stats = {}
        for _, row in sell_df.iterrows():
            triggers = row.get("sell_triggers", [])
            if not isinstance(triggers, list):
                continue
            alpha = row.get("alpha")
            if pd.isna(alpha):
                continue

            for trigger in triggers:
                trigger = str(trigger).strip()
                # Skip boolean-like entries
                if trigger.lower() in ("true", "false", ""):
                    continue

                if trigger not in trigger_stats:
                    trigger_stats[trigger] = {"fires": 0, "hits": 0, "alphas": []}

                trigger_stats[trigger]["fires"] += 1
                if alpha < 0:
                    trigger_stats[trigger]["hits"] += 1
                trigger_stats[trigger]["alphas"].append(alpha)

        results = []
        for trigger, data in trigger_stats.items():
            n = data["fires"]
            if n < 10:
                continue
            hit_rate = data["hits"] / n * 100
            avg_alpha = np.mean(data["alphas"])
            results.append(
                {
                    "trigger": trigger,
                    "fires": n,
                    "hit_rate": round(hit_rate, 1),
                    "avg_alpha": round(avg_alpha, 2),
                    "effectiveness": round(hit_rate * n / 1000, 1),  # hit_rate * frequency
                }
            )

        results.sort(key=lambda x: x["effectiveness"], reverse=True)
        return results

    def suggest_thresholds(self, merged: pd.DataFrame) -> list[dict[str, Any]]:
        """
        Compare current config thresholds against data-optimal values.

        Only suggests changes where improvement > 5% hit rate and n >= 50.
        After collecting all candidate suggestions, applies Benjamini-Hochberg
        FDR correction (via ``fdr_correction``) so that only statistically
        significant threshold improvements are emitted.  Each suggestion is
        tagged with ``fdr_significant: bool``.
        """
        from trade_modules.backtest_stats import fdr_correction

        try:
            with open(self.config_path) as f:
                config = yaml.safe_load(f)
        except Exception as e:
            logger.warning(f"Could not load config: {e}")
            return []

        suggestions = []
        tier_region_combos = [
            ("us", "mega"),
            ("us", "large"),
            ("us", "mid"),
            ("us", "small"),
            ("us", "micro"),
            ("eu", "mega"),
            ("eu", "large"),
            ("eu", "mid"),
            ("hk", "mega"),
            ("hk", "large"),
        ]

        for region, tier in tier_region_combos:
            config_key = f"{region}_{tier}"
            tier_config = config.get(config_key, {})
            if not tier_config:
                continue

            buy_config = tier_config.get("buy", {})
            sell_config = tier_config.get("sell", {})

            # Filter data for this tier-region
            tier_data = merged[(merged["tier"] == tier) & (merged["region"] == region)]

            if len(tier_data) < 50:
                continue

            buy_data = tier_data[tier_data["signal"] == "B"]
            sell_data = tier_data[tier_data["signal"] == "S"]

            # Analyze BUY thresholds
            buy_metrics = {
                "min_upside": "upside",
                "min_buy_percentage": "buy_percentage",
                "min_exret": "exret",
                "min_roe": "roe",
            }

            for config_key_name, metric_col in buy_metrics.items():
                current_val = buy_config.get(config_key_name)
                if current_val is None or metric_col not in buy_data.columns:
                    continue

                suggestion = self._find_optimal_threshold(
                    buy_data, metric_col, current_val, direction="min", signal="B"
                )
                if suggestion:
                    suggestion["tier_region"] = config_key
                    suggestion["config_key"] = config_key_name
                    suggestion["signal_type"] = "BUY"
                    suggestions.append(suggestion)

            # Analyze SELL thresholds
            sell_metrics = {
                "max_exret": "exret",
                "max_upside": "upside",
            }

            for config_key_name, metric_col in sell_metrics.items():
                current_val = sell_config.get(config_key_name)
                if current_val is None or metric_col not in sell_data.columns:
                    continue

                suggestion = self._find_optimal_threshold(
                    sell_data, metric_col, current_val, direction="max", signal="S"
                )
                if suggestion:
                    suggestion["tier_region"] = config_key
                    suggestion["config_key"] = config_key_name
                    suggestion["signal_type"] = "SELL"
                    suggestions.append(suggestion)

        # --- BH FDR correction across all collected suggestions ---
        n_tested = len(suggestions)
        if n_tested > 0:
            p_values = {
                f"{s['tier_region']}_{s['signal_type']}_{s['config_key']}": s["p_value"]
                for s in suggestions
            }
            significant_names = set(fdr_correction(p_values))

            for s in suggestions:
                key = f"{s['tier_region']}_{s['signal_type']}_{s['config_key']}"
                s["fdr_significant"] = key in significant_names

            n_surviving = sum(1 for s in suggestions if s["fdr_significant"])
            logger.info(
                "ThresholdAnalyzer: %d thresholds tested, %d survive BH correction at α=0.05",
                n_tested,
                n_surviving,
            )
        else:
            logger.info("ThresholdAnalyzer: 0 thresholds tested, 0 survive BH correction at α=0.05")

        return suggestions

    @staticmethod
    def _find_optimal_threshold(
        data: pd.DataFrame,
        metric_col: str,
        current_val: float,
        direction: str,
        signal: str,
    ) -> dict[str, Any] | None:
        """
        Find the threshold value that maximizes alpha hit rate (vs SPY).

        Also computes a binomial p-value testing whether the suggested
        hit-rate significantly exceeds 50% (chance level).  The p-value
        is used downstream by ``suggest_thresholds`` for BH FDR correction.

        Args:
            data: DataFrame with metric and alpha columns
            metric_col: Name of metric column
            current_val: Current config threshold value
            direction: 'min' for >= threshold, 'max' for <= threshold
            signal: 'B' or 'S' - determines what counts as a hit

        Returns:
            Suggestion dict or None if no meaningful improvement found
        """
        from scipy.stats import binom

        required_cols = [metric_col, "alpha"]
        if not all(c in data.columns for c in required_cols):
            return None
        valid = data[required_cols].dropna()
        if len(valid) < 50:
            return None

        metric_vals = valid[metric_col].astype(float)
        alphas = valid["alpha"]

        # Test range of thresholds
        percentiles = np.percentile(metric_vals, [10, 20, 30, 40, 50, 60, 70, 80, 90])
        best_hr = -1.0
        best_val = current_val
        best_n_hits = 0
        best_n_obs = 0

        for test_val in percentiles:
            if direction == "min":
                mask = metric_vals >= test_val
            else:
                mask = metric_vals <= test_val

            group_alphas = alphas[mask]
            if len(group_alphas) < 30:
                continue

            if signal == "B":
                n_hits = int((group_alphas > 0).sum())
            else:
                n_hits = int((group_alphas < 0).sum())
            n_obs = len(group_alphas)
            hr = n_hits / n_obs * 100

            if hr > best_hr:
                best_hr = hr
                best_val = round(float(test_val), 1)
                best_n_hits = n_hits
                best_n_obs = n_obs

        # Calculate current hit rate
        if direction == "min":
            current_mask = metric_vals >= current_val
        else:
            current_mask = metric_vals <= current_val

        current_alphas = alphas[current_mask]
        if len(current_alphas) < 10:
            current_hr = 0.0
        elif signal == "B":
            current_hr = float((current_alphas > 0).mean() * 100)
        else:
            current_hr = float((current_alphas < 0).mean() * 100)

        improvement = best_hr - current_hr

        # Only suggest if improvement > 5% and sufficient sample
        if improvement <= 5.0 or best_val == current_val:
            return None

        # Binomial p-value: is the suggested hit-rate significantly > 50%?
        # P(X >= best_n_hits) under H0: p=0.5
        if best_n_obs > 0:
            p_value = float(1.0 - binom.cdf(best_n_hits - 1, best_n_obs, 0.5))
        else:
            p_value = 1.0

        return {
            "current_value": current_val,
            "suggested_value": best_val,
            "current_hit_rate": round(current_hr, 1),
            "suggested_hit_rate": round(best_hr, 1),
            "improvement": round(improvement, 1),
            "sample_size": len(valid),
            "p_value": p_value,
            "n_hits": best_n_hits,
            "n_obs": best_n_obs,
        }

    def analyze_by_regime(self, merged: pd.DataFrame) -> list[dict[str, Any]]:
        """
        Analyze signal performance stratified by market regime.

        Returns per-regime stats for BUY and SELL signals.
        """
        if "regime" not in merged.columns:
            return []

        regime_stats = []
        for regime_val in merged["regime"].dropna().unique():
            regime_df = merged[merged["regime"] == regime_val]

            for signal_type in ["B", "S"]:
                sig_df = regime_df[regime_df["signal"] == signal_type]
                returns = sig_df["stock_return"].dropna()
                n = len(returns)
                if n < 10:
                    continue

                if signal_type == "B":
                    hits = int((returns > 0).sum())
                else:
                    hits = int((returns < 0).sum())

                alphas = sig_df["alpha"].dropna()
                n_alpha = len(alphas)
                if n_alpha > 0:
                    if signal_type == "B":
                        alpha_hits = int((alphas > 0).sum())
                    else:
                        alpha_hits = int((alphas < 0).sum())
                    alpha_hit_rate = round(alpha_hits / n_alpha * 100, 1)
                else:
                    alpha_hit_rate = None

                regime_stats.append(
                    {
                        "regime": str(regime_val),
                        "signal": signal_type,
                        "count": n,
                        "hit_rate": round(hits / n * 100, 1),
                        "alpha_hit_rate": alpha_hit_rate,
                        "mean_return": round(float(returns.mean()), 2),
                        "avg_alpha": round(float(alphas.mean()), 2) if len(alphas) > 0 else None,
                    }
                )

        return regime_stats

    def _print_report(
        self,
        correlations: list[dict[str, Any]],
        trigger_stats: list[dict[str, Any]],
        suggestions: list[dict[str, Any]],
        regime_stats: list[dict[str, Any]] | None = None,
    ) -> None:
        """Print threshold analysis report to console."""
        # Metric predictiveness
        print("\nMETRIC PREDICTIVENESS (correlation with T+30 alpha vs SPY, BUY signals):")
        print("-" * 65)
        for c in correlations:
            corr_str = f"r={c['correlation']:.3f}" if c["correlation"] is not None else "N/A"
            strength = c.get("strength", c.get("note", ""))
            coverage = f"{c['coverage_pct']:.0f}% coverage"
            print(f"  {c['metric']:<20} {corr_str:<12} ({strength}, {coverage})")

        # Sell trigger effectiveness
        if trigger_stats:
            print("\nSELL TRIGGER EFFECTIVENESS (vs SPY):")
            print("-" * 65)
            print(f"  {'Trigger':<30} {'Fires':>7} {'α Hit Rate':>11} {'Avg Alpha':>10}")
            print("  " + "-" * 60)
            for t in trigger_stats[:15]:  # Top 15
                label = (
                    "EFFECTIVE"
                    if t["hit_rate"] >= 65
                    else ("MODERATE" if t["hit_rate"] >= 55 else "WEAK")
                )
                print(
                    f"  {t['trigger']:<30} {t['fires']:>7} "
                    f"{t['hit_rate']:>9.1f}%  {t['avg_alpha']:>8.2f}%  {label}"
                )

        # Threshold suggestions
        if suggestions:
            fdr_count = sum(1 for s in suggestions if s.get("fdr_significant"))
            print(
                f"\nTHRESHOLD SUGGESTIONS ({len(suggestions)} tested, "
                f"{fdr_count} survive BH FDR at α=0.05):"
            )
            print("-" * 85)
            for s in suggestions:
                fdr_tag = "FDR-SIG" if s.get("fdr_significant") else "not-sig"
                print(
                    f"  [{fdr_tag}] {s['tier_region']} {s['signal_type']} {s['config_key']}: "
                    f"current={s['current_value']}, suggested={s['suggested_value']}, "
                    f"hit rate +{s['improvement']:.1f}% "
                    f"(n={s['sample_size']}, p={s.get('p_value', 'N/A'):.4f})"
                )
        else:
            print(
                "\nNo threshold suggestions (current thresholds are near-optimal or insufficient data)."
            )

        # Regime-stratified performance
        if regime_stats:
            print("\nPERFORMANCE BY MARKET REGIME:")
            print("-" * 78)
            signal_names = {"B": "BUY", "S": "SELL"}
            print(
                f"  {'Regime':<12} {'Signal':<6} {'Count':>7} {'Hit Rate':>10} {'α Hit Rate':>11} {'Mean Ret':>10} {'Avg Alpha':>11}"
            )
            print("  " + "-" * 69)
            for rs in sorted(regime_stats, key=lambda x: (x["regime"], x["signal"])):
                sig_name = signal_names.get(rs["signal"], rs["signal"])
                aa = f"{rs['avg_alpha']:.2f}%" if rs.get("avg_alpha") is not None else "N/A"
                ahr = (
                    f"{rs['alpha_hit_rate']:.1f}%"
                    if rs.get("alpha_hit_rate") is not None
                    else "N/A"
                )
                print(
                    f"  {rs['regime']:<12} {sig_name:<6} {rs['count']:>7} "
                    f"{rs['hit_rate']:>9.1f}% {ahr:>10} {rs['mean_return']:>9.2f}% {aa:>11}"
                )

    def _save_report(
        self,
        correlations: list[dict[str, Any]],
        trigger_stats: list[dict[str, Any]],
        suggestions: list[dict[str, Any]],
        regime_stats: list[dict[str, Any]] | None = None,
    ) -> None:
        """Save threshold analysis report to CSV."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        report_path = self.output_dir / "backtest_threshold_report.csv"

        rows = []

        # Correlations section
        for c in correlations:
            rows.append(
                {
                    "section": "metric_predictiveness",
                    "item": c["metric"],
                    "value": c.get("correlation"),
                    "detail": c.get("strength", c.get("note", "")),
                    "coverage": c.get("coverage_pct"),
                    "sample_size": c.get("coverage"),
                }
            )

        # Trigger stats section
        for t in trigger_stats:
            rows.append(
                {
                    "section": "sell_trigger_effectiveness",
                    "item": t["trigger"],
                    "value": t["hit_rate"],
                    "detail": f"fires={t['fires']}, avg_alpha={t['avg_alpha']}%",
                    "coverage": None,
                    "sample_size": t["fires"],
                }
            )

        # Suggestions section
        for s in suggestions:
            fdr_tag = "FDR-significant" if s.get("fdr_significant") else "not-significant"
            rows.append(
                {
                    "section": "threshold_suggestion",
                    "item": f"{s['tier_region']}_{s['signal_type']}_{s['config_key']}",
                    "value": s["suggested_value"],
                    "detail": (
                        f"current={s['current_value']}, improvement=+{s['improvement']}%, "
                        f"p={s.get('p_value', 'N/A')}, {fdr_tag}"
                    ),
                    "coverage": None,
                    "sample_size": s["sample_size"],
                }
            )

        # Regime stats section
        for rs in regime_stats or []:
            ahr = rs.get("alpha_hit_rate", "N/A")
            rows.append(
                {
                    "section": "regime_performance",
                    "item": f"{rs['regime']}_{rs['signal']}",
                    "value": rs["hit_rate"],
                    "detail": (
                        f"mean_return={rs['mean_return']}%, "
                        f"alpha={rs.get('avg_alpha', 'N/A')}, "
                        f"alpha_hit_rate={ahr}"
                    ),
                    "coverage": None,
                    "sample_size": rs["count"],
                }
            )

        if rows:
            pd.DataFrame(rows).to_csv(report_path, index=False)
            print(f"Threshold report saved to: {report_path}")


def run_backtest() -> None:
    """Entry point for backtest CLI command."""
    engine = BacktestEngine()
    engine.run()

    # Run threshold analysis using the generated results
    results_path = engine.output_dir / "backtest_results.csv"
    if results_path.exists():
        results_df = pd.read_csv(results_path)
        if not results_df.empty:
            analyzer = ThresholdAnalyzer()
            analyzer.run(results_df)
