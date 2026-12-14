"""Tel Aviv: eToro ``.IT``, Yahoo ``.TA``, classed as European, admitted once eToro trades it."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import refresh_etoro_universe as R  # noqa: E402

from trade_modules.backtest_engine import _region_for_ticker  # noqa: E402
from trade_modules.committee_synthesis import _infer_currency_zone  # noqa: E402
from trade_modules.concentration_analyzer import _infer_region_from_ticker  # noqa: E402
from trade_modules.config_manager import ConfigManager  # noqa: E402
from trade_modules.fx_sizing import currency_for_ticker  # noqa: E402
from trade_modules.riskfirst.fx import currency_of  # noqa: E402
from trade_modules.trade_config import TradeConfig  # noqa: E402
from yahoofinance.utils.network.rate_limiter import RateLimiter  # noqa: E402

ITEMS = [
    {"instrumentId": 1, "symbol": "AAPL", "displayName": "Apple", "exchangeName": "Nasdaq"},
    {"instrumentId": 2, "symbol": "LUMI.IT", "displayName": "LEUMI", "exchangeName": "Tel Aviv"},
    {"instrumentId": 3, "symbol": "TEVA.IT", "displayName": "TEVA", "exchangeName": "Tel Aviv"},
]


def _resp(status, *executions):
    m = MagicMock(status_code=status)
    m.json.return_value = {"rates": [{"lastExecution": e} for e in executions]}
    return m


def test_the_symbol_is_spelled_yahoos_way_and_is_not_italy():
    assert R.normalize_symbol("LUMI.IT") == "LUMI.TA"
    assert R.normalize_symbol("ENI.IM") == "ENI.MI"
    assert ConfigManager().get_data_fetch_ticker("LUMI.IT") == "LUMI.TA"


def test_it_is_european_everywhere_and_priced_in_shekels():
    assert TradeConfig.get_region_from_ticker("LUMI.TA") == "eu"
    assert _region_for_ticker("LUMI.TA") == "eu"
    assert _infer_region_from_ticker("LUMI.TA") == "EU"
    assert ConfigManager().get_ticker_geography("LUMI.TA") == "EU"
    assert currency_of("LUMI.TA") == currency_for_ticker("LUMI.TA") == "ILS"
    assert _infer_currency_zone("LUMI.TA") == "ILS"


def test_the_rate_limiter_files_it_with_europe():
    region = RateLimiter().get_ticker_region
    assert region("LUMI.TA") == region("SAP.DE") == "EUROPE"
    assert region("AAPL") == "US" and region("0700.HK") == "ASIA"


def test_a_loaded_venue_that_never_traded_is_held_back():
    with patch.object(R.requests, "get", return_value=_resp(200, 0.0, 0.0)):
        assert [i["symbol"] for i in R.drop_unlaunched_venues(ITEMS, "a", "u")] == ["AAPL"]


def test_one_real_trade_admits_the_whole_venue():
    with patch.object(R.requests, "get", return_value=_resp(200, 0.0, 75.6)):
        assert R.drop_unlaunched_venues(ITEMS, "a", "u") == ITEMS


def test_an_outage_is_not_read_as_unlaunched():
    with (
        patch.object(R.requests, "get", return_value=_resp(503)),
        patch.object(R.time, "sleep"),
        pytest.raises(RuntimeError, match="launch check"),
    ):
        R.drop_unlaunched_venues(ITEMS, "a", "u")


def test_no_rates_call_is_made_without_a_gated_venue():
    with patch.object(R.requests, "get") as get:
        assert R.drop_unlaunched_venues(ITEMS[:1], "a", "u") == ITEMS[:1]
    get.assert_not_called()
