# -*- coding: utf-8 -*-
"""
Unit tests for BtcDcaSwingSupportTP.

Run from a Freqtrade virtualenv:

    pytest -q tests/

They cover the parts that used to be silently wrong:
  * confirmed pivots really are lookahead-free
  * the weekly 23 EURC budget is conserved in every branch
  * a missed Monday slot is caught up later in the week
  * take profit sells a fraction of the POSITION, not of the cost basis
  * the reserve is never stuck below the exchange minimum
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

pytest.importorskip("freqtrade")
pytest.importorskip("pandas")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from freqtrade.enums import CandleType  # noqa: E402

# sys.path is prepared by tests/conftest.py
from BtcDcaSwingSupportTP import BtcDcaSwingSupportTP  # noqa: E402


# ----------------------------------------------------------------------
# TEST DOUBLES
# ----------------------------------------------------------------------
class FakeOrder:
    def __init__(self, cost, tag, side, filled=0.0, price=0.0):
        self.safe_cost = cost
        self.safe_filled = filled
        self.safe_price = price
        self.ft_order_tag = tag
        self.ft_order_side = side


class FakeTrade:
    def __init__(self, pair="BTC/EURC", amount=1.0):
        self.pair = pair
        self.amount = amount
        self.stake_amount = 100.0
        self.entry_side = "buy"
        self.exit_side = "sell"
        self.fee_open = 0.001
        self.fee_close = 0.001
        self.has_open_orders = False
        self.nr_of_successful_entries = 1
        self._data = {}

    def get_custom_data(self, key, default=None):
        return self._data.get(key, default)

    def set_custom_data(self, key, value):
        self._data[key] = value


# Freqtrade fills these in during normal config processing; a hand-built
# config has to supply them or IStrategy.__init__ fails on the @informative
# decorators.
MIN_CONFIG = {
    "stake_currency": "EURC",
    "max_open_trades": 1,
    "position_stacking": False,
    "exchange": {"name": "binance", "pair_whitelist": ["BTC/EURC"]},
    "runmode": "backtest",
    "candle_type_def": CandleType.SPOT,
    "trading_mode": "spot",
}


@pytest.fixture
def strategy():
    strat = BtcDcaSwingSupportTP(dict(MIN_CONFIG))
    strat._missing_columns = set()
    return strat


# ----------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------
def test_week_id_is_iso_and_monotonic():
    a = BtcDcaSwingSupportTP._week_id(datetime(2025, 1, 6, tzinfo=timezone.utc))
    b = BtcDcaSwingSupportTP._week_id(datetime(2025, 1, 13, tzinfo=timezone.utc))
    assert b == a + 1
    assert BtcDcaSwingSupportTP._weeks_between(a, b) == 1


def test_weeks_between_across_year_boundary():
    a = 202450
    b = 202502
    assert BtcDcaSwingSupportTP._weeks_between(a, b) == 4


def test_pivot_low_is_not_lookahead():
    """The pivot value may only appear `right` candles AFTER the low."""
    lows = pd.Series([10.0, 9.0, 5.0, 9.5, 10.5, 11.0, 12.0])
    out = BtcDcaSwingSupportTP._pivot_low_confirmed(lows, left=2, right=2)

    # The low sits at index 2; with right=2 it can only be known at index 4.
    assert np.isnan(out[2])
    assert np.isnan(out[3])
    assert out[4] == pytest.approx(5.0)


def test_rsi_bounds_and_trend():
    """A pure uptrend has no losses at all - that is RSI 100, not 50."""
    up = pd.Series(np.linspace(100, 200, 100))
    down = pd.Series(np.linspace(200, 100, 100))

    rsi_up = BtcDcaSwingSupportTP._rsi(up, 14)
    rsi_down = BtcDcaSwingSupportTP._rsi(down, 14)

    assert rsi_up.iloc[-1] == pytest.approx(100.0)
    assert rsi_down.iloc[-1] == pytest.approx(0.0)
    assert rsi_up.between(0, 100).all()
    assert rsi_down.between(0, 100).all()


def test_rsi_is_neutral_on_a_flat_series():
    flat = pd.Series([100.0] * 50)
    rsi = BtcDcaSwingSupportTP._rsi(flat, 14)
    assert (rsi == 50.0).all()


def test_rsi_mixed_series_stays_in_range():
    rng = np.random.default_rng(42)
    prices = pd.Series(100 + np.cumsum(rng.normal(0, 1, 500)))
    rsi = BtcDcaSwingSupportTP._rsi(prices, 14)
    assert rsi.between(0, 100).all()
    assert not rsi.isna().any()


def test_missing_informative_column_is_reported(strategy):
    """A silently missing informative column used to disable whole signals."""
    df = pd.DataFrame({"close": [1.0, 2.0, 3.0]})
    series = strategy._series_or_default(df, "does_not_exist_1d", 0.0)

    assert len(series) == 3
    assert (series == 0.0).all()
    assert "does_not_exist_1d" in strategy._missing_columns


# ----------------------------------------------------------------------
# DISCOUNT LADDER / TRANCHE SIZING
# ----------------------------------------------------------------------
def test_discount_multiplier(strategy):
    # At or above the SMA200 there is no bonus.
    assert strategy._discount_multiplier(0.0) == 1.0
    assert strategy._discount_multiplier(0.5) == 1.0
    assert strategy._discount_multiplier(float("nan")) == 1.0

    # 20% below the SMA200 with scale 1.5 -> 1.30
    assert strategy._discount_multiplier(-0.20) == pytest.approx(1.30)

    # Capped by discount_mult_max.
    assert strategy._discount_multiplier(-5.0) == pytest.approx(
        float(strategy.discount_mult_max.value)
    )


def test_tranche_deploys_whole_reserve_instead_of_getting_stuck(strategy):
    """
    reserve * s1_ratio would be 3 EURC, which is under the Binance minimum.
    The old code returned nothing and the reserve stayed stuck forever.
    """
    stake = strategy._tranche(
        reserve=10.0, ratio=0.30, dev_sma200=0.0, min_stake=5.0, max_stake=1000.0
    )
    assert stake == pytest.approx(10.0)


def test_tranche_returns_zero_when_reserve_below_minimum(strategy):
    stake = strategy._tranche(
        reserve=3.0, ratio=0.30, dev_sma200=0.0, min_stake=5.0, max_stake=1000.0
    )
    assert stake == 0.0


def test_tranche_never_exceeds_reserve(strategy):
    stake = strategy._tranche(
        reserve=100.0, ratio=1.0, dev_sma200=-0.5, min_stake=5.0, max_stake=1000.0
    )
    assert stake <= 100.0


# ----------------------------------------------------------------------
# WEEKLY BUDGET
# ----------------------------------------------------------------------
MONDAY_12_VIENNA = datetime(2025, 1, 6, 11, 0, tzinfo=timezone.utc)
MONDAY_08_VIENNA = datetime(2025, 1, 6, 7, 0, tzinfo=timezone.utc)
WEDNESDAY_VIENNA = datetime(2025, 1, 8, 11, 0, tzinfo=timezone.utc)


def _budget(strategy, trade, when, pump=False, min_stake=5.0):
    return strategy._weekly_budget(
        trade=trade,
        current_time=when,
        week_id=BtcDcaSwingSupportTP._week_id(when),
        pump=pump,
        min_stake=min_stake,
        max_stake=1000.0,
    )


def test_weekly_budget_normal_week_conserves_23_eur(strategy):
    trade = FakeTrade()
    result = _budget(strategy, trade, MONDAY_12_VIENNA)

    assert result is not None
    stake, tag = result
    assert stake == pytest.approx(15.0)
    assert tag.startswith("dca_base_")
    # 23 - 15 = 8 goes to the reserve immediately.
    assert strategy._get_reserve(trade) == pytest.approx(8.0)


def test_weekly_budget_pump_week_conserves_23_eur(strategy):
    trade = FakeTrade()
    stake, _ = _budget(strategy, trade, MONDAY_12_VIENNA, pump=True)

    assert stake == pytest.approx(5.0)
    assert strategy._get_reserve(trade) == pytest.approx(18.0)


def test_weekly_budget_runs_only_once_per_week(strategy):
    trade = FakeTrade()
    assert _budget(strategy, trade, MONDAY_12_VIENNA) is not None
    assert _budget(strategy, trade, WEDNESDAY_VIENNA) is None
    assert strategy._get_reserve(trade) == pytest.approx(8.0)


def test_weekly_budget_catches_up_after_a_missed_monday(strategy):
    """The old code required hour_local == 10 exactly; the week was lost."""
    trade = FakeTrade()
    result = _budget(strategy, trade, WEDNESDAY_VIENNA)

    assert result is not None
    assert strategy._get_reserve(trade) == pytest.approx(8.0)


def test_weekly_budget_does_not_fire_before_the_slot(strategy):
    trade = FakeTrade()
    assert _budget(strategy, trade, MONDAY_08_VIENNA) is None
    assert strategy._get_reserve(trade) == pytest.approx(0.0)


def test_weekly_budget_below_min_stake_moves_everything_to_reserve(strategy):
    """The old code marked the week done and dropped the 15 EURC entirely."""
    trade = FakeTrade()
    result = _budget(strategy, trade, MONDAY_12_VIENNA, min_stake=50.0)

    assert result is None
    assert strategy._get_reserve(trade) == pytest.approx(23.0)


def test_weekly_budget_reconciles_actual_fill(strategy):
    trade = FakeTrade()
    stake, tag = _budget(strategy, trade, MONDAY_12_VIENNA)
    assert stake == pytest.approx(15.0)

    # Only 14.20 EURC really got filled.
    order = FakeOrder(cost=14.20, tag=tag, side="buy")
    strategy.order_filled("BTC/EURC", trade, order, MONDAY_12_VIENNA)

    # 8.00 reserved at signal time + 0.80 unspent = 8.80; total is still 23.
    assert strategy._get_reserve(trade) == pytest.approx(8.80)
    assert strategy._get_reserve(trade) + 14.20 == pytest.approx(23.0)


def test_weekly_budget_refunds_a_never_filled_base_buy(strategy):
    trade = FakeTrade()
    _budget(strategy, trade, MONDAY_12_VIENNA)
    assert strategy._get_reserve(trade) == pytest.approx(8.0)

    # The order never fills; next week the 15 EURC is refunded to the reserve
    # on top of that week's own contribution.
    next_monday = datetime(2025, 1, 13, 11, 0, tzinfo=timezone.utc)
    _budget(strategy, trade, next_monday)

    assert strategy._get_reserve(trade) == pytest.approx(8.0 + 15.0 + 8.0)


# ----------------------------------------------------------------------
# SUPPORT BUY ACCOUNTING
# ----------------------------------------------------------------------
def test_support_buy_deducts_actual_fill_from_reserve(strategy):
    trade = FakeTrade()
    strategy._store_cash(trade, reserve=50.0)

    order = FakeOrder(cost=20.0, tag="dca_s2_202502", side="buy")
    strategy.order_filled("BTC/EURC", trade, order, MONDAY_12_VIENNA)

    assert strategy._get_reserve(trade) == pytest.approx(30.0)


def test_reserve_never_goes_negative(strategy):
    trade = FakeTrade()
    strategy._store_cash(trade, reserve=5.0)

    order = FakeOrder(cost=20.0, tag="dca_s1_202502", side="buy")
    strategy.order_filled("BTC/EURC", trade, order, MONDAY_12_VIENNA)

    assert strategy._get_reserve(trade) == pytest.approx(0.0)


# ----------------------------------------------------------------------
# TAKE PROFIT
# ----------------------------------------------------------------------
def _tp(strategy, trade, sold_cycle=0.0, profit=0.6, rate=100_000.0, hard=True):
    return strategy._take_profit(
        trade=trade,
        week_id=202502,
        tp_soft_signal=True,
        tp_hard_signal=hard,
        sold_cycle=sold_cycle,
        current_exit_rate=rate,
        current_exit_profit=profit,
        min_stake=5.0,
    )


def test_hard_tp_sells_a_fraction_of_the_position_not_the_cost_basis(strategy):
    """
    trade.amount = 1 BTC at 100k -> 15% of the POSITION is 15 000 EURC.
    The old code sold 0.15 * stake_amount (100 EURC) = 15 EURC, i.e. it used
    the cost basis and released only ~10% of the coins at +50% profit.
    """
    trade = FakeTrade(amount=1.0)
    result = _tp(strategy, trade)

    assert result is not None
    stake, tag = result
    assert stake == pytest.approx(-15_000.0)
    assert tag.startswith("tp_hard_")
    assert trade.get_custom_data("tp_planned_fraction") == pytest.approx(0.15)


def test_tp_respects_the_remaining_cycle_budget(strategy):
    trade = FakeTrade(amount=1.0)
    # 30% already sold, cap is 35% -> only 5% may still be sold.
    result = _tp(strategy, trade, sold_cycle=0.30)

    stake, _ = result
    assert stake == pytest.approx(-5_000.0)


def test_tp_blocked_once_the_cycle_cap_is_reached(strategy):
    trade = FakeTrade(amount=1.0)
    assert _tp(strategy, trade, sold_cycle=0.35) is None


def test_tp_blocked_below_the_minimum_profit(strategy):
    trade = FakeTrade(amount=1.0)
    # +20% is below both tp_soft_min_profit (30%) and tp_hard (50%).
    assert _tp(strategy, trade, profit=0.20) is None


def test_soft_tp_used_when_only_the_soft_signal_is_active(strategy):
    trade = FakeTrade(amount=1.0)
    result = _tp(strategy, trade, profit=0.35, hard=False)

    stake, tag = result
    assert tag.startswith("tp_soft_")
    assert stake == pytest.approx(-10_000.0)


def test_tp_skipped_when_the_slice_is_below_min_stake(strategy):
    """A 15% slice of a tiny position is below the exchange minimum."""
    trade = FakeTrade(amount=1.0)
    result = strategy._take_profit(
        trade=trade,
        week_id=202502,
        tp_soft_signal=False,
        tp_hard_signal=True,
        sold_cycle=0.0,
        current_exit_rate=20.0,   # position worth 20 EURC, 15% = 3 EURC
        current_exit_profit=0.6,
        min_stake=5.0,
    )
    assert result is None


def test_tp_week_is_only_locked_after_the_order_fills(strategy):
    """A cancelled TP order must not block the whole week."""
    trade = FakeTrade(amount=1.0)
    _tp(strategy, trade)

    # Nothing filled yet -> the week is still open.
    assert strategy._get_int(trade, "last_tp_week", 0) == 0
    assert strategy._get_float(trade, "tp_cycle_sold", 0.0) == 0.0


def test_tp_fill_splits_proceeds_between_bank_and_reserve(strategy):
    trade = FakeTrade(amount=1.0)
    _tp(strategy, trade)

    when = datetime(2025, 1, 6, 11, 0, tzinfo=timezone.utc)
    order = FakeOrder(cost=1000.0, tag="tp_hard_202502", side="sell")
    strategy.order_filled("BTC/EURC", trade, order, when)

    net = 1000.0 * (1 - 0.001)
    share = float(strategy.tp_profit_bank_ratio.value)

    assert strategy._get_bank(trade) == pytest.approx(net * share)
    assert strategy._get_reserve(trade) == pytest.approx(net * (1 - share))
    assert strategy._get_float(trade, "tp_cycle_sold", 0.0) == pytest.approx(0.15)
    assert strategy._get_int(trade, "last_tp_week", 0) == 202502


# ----------------------------------------------------------------------
# INITIAL ENTRY ACCOUNTING
# ----------------------------------------------------------------------
def test_initial_entry_seeds_the_weekly_reserve(strategy):
    trade = FakeTrade()
    order = FakeOrder(cost=15.0, tag="initial_monday", side="buy")
    strategy.order_filled("BTC/EURC", trade, order, MONDAY_12_VIENNA)

    assert strategy._get_reserve(trade) == pytest.approx(8.0)
    assert strategy._get_int(trade, "last_budget_week", 0) == 202502


def test_initial_entry_during_pump_seeds_more_reserve(strategy):
    trade = FakeTrade()
    order = FakeOrder(cost=5.0, tag="initial_monday", side="buy")
    strategy.order_filled("BTC/EURC", trade, order, MONDAY_12_VIENNA)

    assert strategy._get_reserve(trade) == pytest.approx(18.0)


# ----------------------------------------------------------------------
# STATE WRITES
# ----------------------------------------------------------------------
def test_set_if_changed_does_not_rewrite_identical_values(strategy):
    trade = FakeTrade()
    writes = []

    original = trade.set_custom_data

    def spy(key, value):
        writes.append(key)
        original(key, value)

    trade.set_custom_data = spy

    BtcDcaSwingSupportTP._set_if_changed(trade, "tp_cycle_sold", 0.0)
    BtcDcaSwingSupportTP._set_if_changed(trade, "tp_cycle_sold", 0.0)
    BtcDcaSwingSupportTP._set_if_changed(trade, "tp_cycle_sold", 0.0)

    assert writes == ["tp_cycle_sold"]
