# -*- coding: utf-8 -*-
"""
BtcDcaSwingTrend
================

Trend-adaptive exits on top of BtcDcaSwingHybrid.

Every comparison in this project ended the same way: the ranking of the
strategies FLIPS with the terminal price. Selling more won in the 2022
bear and the 2025-2026 drawdown, holding won in every uptrend, and no
fixed setting dominated. Until now the strategy had no idea which of the
two it was in.

Trend is read off two timeframes, both on completed candles only:

    trend_up_1d = EMA50 > EMA200 and close > EMA50   (daily)
    trend_up_4h = EMA50 > EMA200                     (4h)
    trend_score = trend_up_1d + trend_up_4h          (0, 1 or 2)

Two independent adaptations, each separately switchable so their
contributions can be measured apart:

1. TREND-SCALED EXIT SIZE
   The take-profit trigger is untouched; only the size changes.
   score 2 (both timeframes up) -> sell less, the trend is intact
   score 1 (mixed)              -> unchanged
   score 0 (both down)          -> sell more, the trend is gone

2. REGIME EXIT
   An extra exit fired when the trend ROLLS OVER from a strong reading
   while price is still extended above the 200D SMA. This is the one
   thing the overheat trigger cannot express: it sells because the trend
   broke, not because RSI is high.

   It deliberately requires `regime_exit_min_dev` so it can only fire
   from a height. Selling into a downtrend that is already underway is
   selling low, which is the opposite of what the earlier measurements
   rewarded - what won was selling BEFORE the drop.

CAUTION
-------
Regime switching is the easiest place in this whole project to fool
yourself. In-sample a trend filter always looks good because the turns
are visible in hindsight; out of sample it whipsaws. Treat any
improvement here as unproven until it shows up on both pairs AND in the
per-period breakdown.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import numpy as np
from pandas import DataFrame, Series

from freqtrade.persistence import Trade
from freqtrade.strategy import BooleanParameter, DecimalParameter, IntParameter, informative

from BtcDcaSwingHybrid import BtcDcaSwingHybrid

logger = logging.getLogger(__name__)


class BtcDcaSwingTrend(BtcDcaSwingHybrid):
    # ------------------------------------------------------------------
    # TREND DEFINITION
    # ------------------------------------------------------------------
    trend_fast = IntParameter(20, 100, default=50, space="sell", optimize=True)
    trend_slow = IntParameter(100, 300, default=200, space="sell", optimize=True)

    # ------------------------------------------------------------------
    # 1. TREND-SCALED EXIT SIZE
    # ------------------------------------------------------------------
    trend_scale_enable = BooleanParameter(default=True, space="sell", optimize=True)
    trend_mult_up = DecimalParameter(
        0.2, 1.0, default=0.60, decimals=2, space="sell", optimize=True
    )
    trend_mult_mixed = DecimalParameter(
        0.5, 1.5, default=1.00, decimals=2, space="sell", optimize=True
    )
    trend_mult_down = DecimalParameter(
        1.0, 3.0, default=2.00, decimals=2, space="sell", optimize=True
    )

    # ------------------------------------------------------------------
    # 2. REGIME EXIT
    # ------------------------------------------------------------------
    regime_exit_enable = BooleanParameter(default=True, space="sell", optimize=True)
    regime_exit_fraction = DecimalParameter(
        0.05, 0.50, default=0.20, decimals=2, space="sell", optimize=True
    )
    # Only de-risk from a height - never sell into an established decline.
    regime_exit_min_dev = DecimalParameter(
        0.00, 0.50, default=0.10, decimals=2, space="sell", optimize=True
    )
    regime_exit_min_profit = DecimalParameter(
        0.00, 1.00, default=0.20, decimals=2, space="sell", optimize=True
    )
    # How long a rollover stays actionable, in hours.
    regime_exit_window = IntParameter(6, 168, default=48, space="sell", optimize=True)

    # ------------------------------------------------------------------
    # INDICATORS
    # ------------------------------------------------------------------
    @informative("4h")
    def populate_indicators_4h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators_4h(dataframe, metadata)
        fast = dataframe["close"].ewm(span=int(self.trend_fast.value), adjust=False).mean()
        slow = dataframe["close"].ewm(span=int(self.trend_slow.value), adjust=False).mean()
        dataframe["trend_up"] = (fast > slow).astype("int")
        return dataframe

    @informative("1d")
    def populate_indicators_1d(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators_1d(dataframe, metadata)
        fast = dataframe["close"].ewm(span=int(self.trend_fast.value), adjust=False).mean()
        slow = dataframe["close"].ewm(span=int(self.trend_slow.value), adjust=False).mean()
        dataframe["trend_up"] = ((fast > slow) & (dataframe["close"] > fast)).astype("int")
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators(dataframe, metadata)

        up_1d = dataframe.get("trend_up_1d")
        up_4h = dataframe.get("trend_up_4h")
        if up_1d is None or up_4h is None:
            logger.error("Trend columns missing - trend adaptation is inactive.")
            dataframe["trend_score"] = 1
            dataframe["regime_rollover"] = 0
        else:
            score = (
                up_1d.ffill().fillna(0).astype("int")
                + up_4h.ffill().fillna(0).astype("int")
            )
            dataframe["trend_score"] = score

            # Rollover: was fully up, is not any more. Kept actionable for
            # a window so a single candle does not have to catch it.
            was_strong = (score.shift(1) == 2) & (score < 2)
            window = max(1, int(self.regime_exit_window.value))
            dataframe["regime_rollover"] = (
                was_strong.rolling(window, min_periods=1).max().fillna(0).astype("int")
            )

        for col in ("trend_score", "regime_rollover"):
            dataframe[f"{col}_conf"] = dataframe[col].shift(1).fillna(0)

        return dataframe

    # ------------------------------------------------------------------
    # SIZING
    # ------------------------------------------------------------------
    def _trend_multiplier(self, trend_score: int) -> float:
        if not self.trend_scale_enable.value:
            return 1.0
        if trend_score >= 2:
            return float(self.trend_mult_up.value)
        if trend_score == 1:
            return float(self.trend_mult_mixed.value)
        return float(self.trend_mult_down.value)

    def _take_profit(self, *args, **kwargs):
        """Parent trigger and resistance scaling, then the trend factor."""
        # The parent's adjust_trade_position calls this without a trend
        # argument, so the score is stashed on the instance just before.
        # Defaulting to 1 here would silently disable the whole feature.
        stashed = getattr(self, "_pending_trend_score", 1)
        trend_score = int(kwargs.pop("trend_score", stashed) or 0)
        result = super()._take_profit(*args, **kwargs)
        if result is None:
            return None

        mult = self._trend_multiplier(trend_score)
        if mult == 1.0:
            return result

        stake, tag = result
        trade: Trade = kwargs.get("trade") or args[0]
        min_stake = kwargs.get("min_stake")
        rate = float(kwargs.get("current_exit_rate") or 0.0)

        scaled = float(stake) * mult
        planned = self._get_float(trade, "tp_planned_fraction", 0.0) * mult
        planned = min(planned, float(self.tp_max_cycle_fraction.value))

        if rate > 0:
            remaining = float(trade.amount) - abs(scaled) / rate
            if remaining <= 0:
                return result
            if min_stake is not None and remaining * rate < min_stake:
                return result
        if min_stake is not None and abs(scaled) < min_stake:
            return result

        self._set_if_changed(trade, "tp_planned_fraction", float(planned))
        return scaled, tag

    # ------------------------------------------------------------------
    # REGIME EXIT
    # ------------------------------------------------------------------
    def _regime_exit(self, trade: Trade, week_id: int, rollover: bool,
                     dev_sma200: float, current_exit_rate: float,
                     current_exit_profit: float, min_stake: Optional[float]):
        if not self.regime_exit_enable.value or not rollover:
            return None
        if self._get_int(trade, "last_regime_exit_week", 0) == week_id:
            return None
        if current_exit_profit < float(self.regime_exit_min_profit.value):
            return None
        if not np.isfinite(dev_sma200) or dev_sma200 < float(self.regime_exit_min_dev.value):
            return None

        try:
            amount = float(trade.amount)
            rate = float(current_exit_rate)
        except Exception:
            return None
        if amount <= 0 or rate <= 0:
            return None

        frac = float(self.regime_exit_fraction.value)
        sell_amount = amount * frac
        stake = sell_amount * rate
        remaining = (amount - sell_amount) * rate
        if min_stake is not None and (stake < min_stake or remaining < min_stake):
            return None

        self._set_if_changed(trade, "last_regime_exit_week", week_id)
        logger.info(
            "%s: trend rolled over at %.1f%% above the 200D SMA - "
            "selling %.0f%% (%.2f %s) at %.1f%% profit.",
            trade.pair, dev_sma200 * 100, frac * 100, stake,
            self._quote_currency, current_exit_profit * 100,
        )
        return -float(stake), f"regime_exit_{week_id}"

    # ------------------------------------------------------------------
    # POSITION MANAGEMENT
    # ------------------------------------------------------------------
    def adjust_trade_position(self, trade: Trade, current_time: datetime,
                              current_rate: float, current_profit: float,
                              min_stake: Optional[float], max_stake: float,
                              current_entry_rate: float, current_exit_rate: float,
                              current_entry_profit: float, current_exit_profit: float,
                              **kwargs):
        if trade.has_open_orders:
            return None

        dataframe, _ = self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)
        if dataframe is None or dataframe.empty:
            return None
        last = dataframe.iloc[-1].squeeze()

        trend_score = int(last.get("trend_score_conf", 1) or 0)
        rollover = bool(last.get("regime_rollover_conf", 0))
        try:
            dev = float(last.get("dev_sma200_conf", np.nan))
        except Exception:
            dev = float("nan")

        # The regime exit runs before the parent so a rollover is not
        # missed while the weekly budget or an overheat exit takes the slot.
        regime = self._regime_exit(
            trade=trade, week_id=self._week_id(current_time), rollover=rollover,
            dev_sma200=dev, current_exit_rate=current_exit_rate,
            current_exit_profit=current_exit_profit, min_stake=min_stake,
        )
        if regime is not None:
            return regime

        self._pending_trend_score = trend_score
        return super().adjust_trade_position(
            trade, current_time, current_rate, current_profit, min_stake, max_stake,
            current_entry_rate, current_exit_rate, current_entry_profit,
            current_exit_profit, **kwargs,
        )

    # ------------------------------------------------------------------
    # ACCOUNTING
    # ------------------------------------------------------------------
    def order_filled(self, pair: str, trade: Trade, order, current_time: datetime,
                     **kwargs) -> None:
        tag = order.ft_order_tag or ""
        if order.ft_order_side == trade.exit_side and tag.startswith("regime_exit_"):
            # Same split as a take profit, but it does not consume the
            # overheat cycle budget - it is a different decision.
            try:
                fee = float(trade.fee_close or 0.0)
            except Exception:
                fee = 0.0
            net = max(0.0, self._filled_quote_value(order) * (1 - max(0.0, fee)))
            share = max(0.0, min(1.0, float(self.tp_profit_bank_ratio.value)))
            self._store_cash(
                trade,
                reserve=self._get_reserve(trade) + net * (1 - share),
                profit_bank=self._get_bank(trade) + net * share,
            )
            return
        return super().order_filled(pair, trade, order, current_time, **kwargs)
