# -*- coding: utf-8 -*-
"""
BtcSwingStopLoss
================

Spot only. Adds one thing to BtcDcaSwingHybrid: a stop that fires on a
CONFIRMED break of a rising support trendline, and only while the position
is still around breakeven - so the exit happens at roughly zero profit or
a small loss rather than after the damage is done.

    trigger   confirmed break (break the line, return to it, then take out
              the extreme the move turned back from) on the 4h frame
    gate      current profit inside [sl_floor, sl_ceiling], a band around
              breakeven
    action    sell sl_fraction of the position

The band is the whole point. Below it the position is already deeply
underwater and selling locks in the loss at what has repeatedly measured
as a bottom; above it the position is in real profit and the normal
take-profit is the right tool. The stop is for the narrow case the user
asked about: it turned against you, get out near flat.

4h rather than daily because on the daily frame the confirmation produced
one downside event in eight years.

WHAT THE SIGNAL MEASURED BEFORE THIS WAS BUILT
----------------------------------------------
Absolute forward return after a confirmed downside break, BTC/USDT 4h:

    channel break down    n=71   30d  +0.1%   90d  +3.2%
    trendline break down  n=66   30d  +3.6%   90d  +9.9%

Price went UP on average after the signal, so the trigger has no measured
ability to predict a decline. The band is what keeps that from being
expensive: a narrow, cheap exit near breakeven rather than a directional
call.

MEASURED RESULT: IT BARELY FIRES, AND BARELY MATTERS
-----------------------------------------------------
Full cycle 2019-2026, 12,000 wallet:

                      BTC/USDT   BTC/EUR
    plain DCA           35,158    19,202
    hybrid              32,556    17,017
    + this stop         32,302    16,894      5-6 stops in 7.5 years

All eight one-year windows, 2,000 wallet, stops in the n column:

    window   phase           BTC     DCA     v4b    stop   n   st-DCA
    2019     recovery       +94%   2,193   2,189   2,189   0       -4
    2020     covid + bull  +303%   4,625   4,276   4,276   0     -349
    2021     cycle top      +59%   2,027   2,064   2,047   1      +20
    2022     full bear      -65%   1,542   1,543   1,543   1       +1
    2023     recovery      +156%   2,728   2,725   2,693   1      -35
    2024     bull to ATH   +120%   2,677   2,651   2,556   2     -121
    2025     ATH then fade   -7%   1,828   1,827   1,849   2      +21
    last12   drawdown       -46%   1,676   1,675   1,678   2       +2
    sum                           19,295  18,950  18,830   9     -465

Nine stops across eight years. The two down years it was built for -
2022 and the last twelve months - it moved by +1 and +2 on a 2,000
wallet, and the 2022 drawdown stayed at 22.85%. The gains it does show
(+20 in 2021, +21 in 2025) come at the cycle top and the fade, not in
the bear; the losses come in the bull years (-121 in 2024, -35 in 2023).
Against v4b over all eight windows it is -120.

The reason is the band itself, and it is a real design tension rather
than a tuning problem. Requiring the position to sit within [-8%, +5%]
is what stops it dumping a deeply underwater position at the low - and
it is also why it almost never applies. In a falling year the position
drops through the floor of the band within weeks and stays there; in a
rising year it is far above the ceiling. The window where the stop is
both applicable and useful is narrow enough that it cannot move the
outcome.

Widening the band would make it fire more, into a signal already measured
as marking bottoms. Shipped switchable, off nothing - the numbers say it
neither helps nor hurts much either way.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import numpy as np
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import BooleanParameter, DecimalParameter, IntParameter, informative

from BtcDcaSwingHybrid import BtcDcaSwingHybrid
from trendline_util import confirmed_breaks, confirmed_pivots, fit_lines

logger = logging.getLogger(__name__)


class BtcSwingStopLoss(BtcDcaSwingHybrid):
    # ------------------------------------------------------------------
    # THE STOP
    # ------------------------------------------------------------------
    sl_enable = BooleanParameter(default=True, space="sell", optimize=True)

    # The breakeven band the stop is allowed to act in.
    sl_floor = DecimalParameter(
        -0.30, 0.00, default=-0.08, decimals=2, space="sell", optimize=True
    )
    sl_ceiling = DecimalParameter(
        0.00, 0.30, default=0.05, decimals=2, space="sell", optimize=True
    )
    sl_fraction = DecimalParameter(
        0.10, 1.00, default=0.50, decimals=2, space="sell", optimize=True
    )
    # How long before the stop may fire again.
    sl_cooldown_weeks = IntParameter(1, 26, default=4, space="sell", optimize=True)

    # ------------------------------------------------------------------
    # TRENDLINE FITTING (4h)
    # ------------------------------------------------------------------
    sl_tolerance = DecimalParameter(
        0.005, 0.050, default=0.015, decimals=3, space="sell", optimize=True
    )
    sl_min_touches = IntParameter(3, 6, default=3, space="sell", optimize=True)
    sl_break_buffer = DecimalParameter(
        0.000, 0.050, default=0.010, decimals=3, space="sell", optimize=True
    )

    @informative("4h")
    def populate_indicators_4h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators_4h(dataframe, metadata)
        lo = dataframe["low"].to_numpy()
        hi = dataframe["high"].to_numpy()
        cl = dataframe["close"].to_numpy()

        idx, val, known = confirmed_pivots(lo, self.pivot_left, self.pivot_right, low=True)
        line, slope, _t, _m = fit_lines(
            idx, val, known, len(cl),
            tolerance=float(self.sl_tolerance.value),
            min_touches=int(self.sl_min_touches.value),
            lookback=12, want_support=True,
        )
        # Only a RISING support means anything - breaking a line that was
        # already pointing down says nothing new.
        rising = np.where(np.isfinite(slope) & (slope > 0), line, np.nan)
        dataframe["sl_line"] = rising
        dataframe["sl_break"] = confirmed_breaks(
            cl, lo, hi, rising, float(self.sl_break_buffer.value), True
        )
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators(dataframe, metadata)
        src = dataframe.get("sl_break_4h")
        if src is None:
            logger.error("sl_break_4h missing - the stop is inactive.")
            dataframe["sl_break_4h"] = 0
            src = dataframe["sl_break_4h"]
        dataframe["sl_break_4h_conf"] = src.ffill().fillna(0).shift(1).fillna(0)
        return dataframe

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
        week_id = self._week_id(current_time)

        if (self.sl_enable.value and bool(last.get("sl_break_4h_conf", 0))):
            last_week = self._get_int(trade, "last_sl_week", 0)
            cooldown = int(self.sl_cooldown_weeks.value)
            far_enough = (
                last_week == 0
                or self._weeks_between(last_week, week_id) >= cooldown
            )
            in_band = (
                float(self.sl_floor.value)
                <= current_exit_profit
                <= float(self.sl_ceiling.value)
            )
            if far_enough and in_band:
                try:
                    amount, rate = float(trade.amount), float(current_exit_rate)
                except Exception:
                    amount = rate = 0.0
                frac = float(self.sl_fraction.value)
                if amount > 0 and rate > 0 and frac > 0:
                    stake = amount * frac * rate
                    rest = amount * (1 - frac) * rate
                    ok = min_stake is None or (
                        stake >= min_stake and (frac >= 1.0 or rest >= min_stake)
                    )
                    if ok:
                        self._set_if_changed(trade, "last_sl_week", week_id)
                        logger.info(
                            "%s: confirmed trendline break at %.1f%% profit - "
                            "stopping out %.0f%% (%.2f %s).",
                            trade.pair, current_exit_profit * 100, frac * 100,
                            stake, self._quote_currency,
                        )
                        return -float(stake), f"sl_break_{week_id}"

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
        if order.ft_order_side == trade.exit_side and tag.startswith("sl_break_"):
            try:
                fee = float(trade.fee_close or 0.0)
            except Exception:
                fee = 0.0
            net = max(0.0, self._filled_quote_value(order) * (1 - max(0.0, fee)))
            # A stop is capital preservation, so the proceeds go to the
            # reserve to be redeployed, not to the profit bank.
            self._store_cash(trade, reserve=self._get_reserve(trade) + net)
            return
        return super().order_filled(pair, trade, order, current_time, **kwargs)
