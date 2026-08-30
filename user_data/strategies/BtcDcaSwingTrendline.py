# -*- coding: utf-8 -*-
"""
BtcDcaSwingTrendline
====================

A real trendline break exit, on top of BtcDcaSwingHybrid.

Not an EMA filter. A line is anchored on two confirmed swing pivots and
extended forward; every other confirmed pivot within `tolerance` counts
as a touch, and lines with fewer than `tl_min_touches` are discarded.
Fitted on the 1d frame and on a weekly frame resampled from it.

WHY THIS AND NOT THE EMA VERSION
--------------------------------
BtcDcaSwingTrend failed for a structural reason: it scaled the size of
the OVERHEAT exit, and the overheat exit only ever fires when the market
is hot - on those days the trend reads "up" 97% of the time, so the
filter was a constant. Both trend definitions collapsed to identical
results, which is what gave it away.

A trendline BREAK is different: it can fire in any regime, including one
where RSI is nowhere near overbought. It is the one exit the strategy
has been missing - it sells because structure broke, not because the
market got hot.

Only RISING support lines are watched. Breaking a falling support line
says nothing; the line was already pointing down.

Coverage measured on BTC/USDT, 3 touches, tolerance 1.5%:
    1d support     67% of bars carry a valid line
    1w support     33%
Raising the requirement to 4 touches drops the weekly to 1%, which is
why 3 is the default.

MEASURED RESULT: IT DOES NOT WORK
---------------------------------
BTC/USDT 2019-2026, corrected accounting from a 12,000 wallet:

    plain DCA (never sells)      35,158
    BtcDcaSwingHybrid            32,556
    trendline break, 1d + 1w     24,432   <- this
    trendline break, 1d only     24,138
    trendline break, loose tol   23,935

BTC/EUR agrees: 37.36% against 41.81% for the hybrid.

The line fitting itself is fine - the exit is what is wrong. 63 breaks
fired at an average price percentile of 62, and thirty days later the
price was HIGHER in 35 of 63 cases (56%). In 2019 it sold at 4,141,
5,131, 5,257 and 5,524 into moves that ran +29% to +55% within the month.

A support break in a volatile uptrend is mostly noise: price dips under
the line, the line is redrawn, the move continues. Selling on it is
selling into weakness, which is the one thing every measurement in this
project has punished. Making the tolerance looser or dropping the weekly
leg does not help - all three variants land within 500 of each other.

Kept for the record. Not adopted, and tl_exit_enable defaults to off.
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
from trendline_util import confirmed_pivots, fit_lines

logger = logging.getLogger(__name__)


class BtcDcaSwingTrendline(BtcDcaSwingHybrid):
    # ------------------------------------------------------------------
    # LINE FITTING
    # ------------------------------------------------------------------
    tl_min_touches = IntParameter(3, 6, default=3, space="sell", optimize=True)
    tl_tolerance_1d = DecimalParameter(
        0.005, 0.050, default=0.015, decimals=3, space="sell", optimize=True
    )
    tl_tolerance_1w = DecimalParameter(
        0.010, 0.060, default=0.025, decimals=3, space="sell", optimize=True
    )
    tl_lookback = IntParameter(6, 20, default=12, space="sell", optimize=True)

    # ------------------------------------------------------------------
    # BREAK EXIT
    # ------------------------------------------------------------------
    tl_exit_enable = BooleanParameter(default=False, space="sell", optimize=True)
    # How far below the line counts as a break rather than a wick.
    tl_break_buffer = DecimalParameter(
        0.000, 0.050, default=0.010, decimals=3, space="sell", optimize=True
    )
    tl_exit_fraction_1d = DecimalParameter(
        0.05, 0.50, default=0.15, decimals=2, space="sell", optimize=True
    )
    # A weekly line breaking is the more significant event.
    tl_exit_fraction_1w = DecimalParameter(
        0.10, 0.80, default=0.35, decimals=2, space="sell", optimize=True
    )
    tl_exit_min_profit = DecimalParameter(
        0.00, 1.00, default=0.10, decimals=2, space="sell", optimize=True
    )
    # Only act on lines that were pointing up.
    tl_require_rising = BooleanParameter(default=True, space="sell", optimize=True)

    # ------------------------------------------------------------------
    # INDICATORS
    # ------------------------------------------------------------------
    def _support_line(self, lows: np.ndarray, tolerance: float) -> tuple:
        idx, val, known = confirmed_pivots(
            lows, self.pivot_left, self.pivot_right, low=True
        )
        return fit_lines(
            idx, val, known, len(lows),
            tolerance=tolerance,
            min_touches=int(self.tl_min_touches.value),
            lookback=int(self.tl_lookback.value),
            want_support=True,
        )

    @informative("1d")
    def populate_indicators_1d(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators_1d(dataframe, metadata)

        line, slope, touch, _ = self._support_line(
            dataframe["low"].to_numpy(), float(self.tl_tolerance_1d.value)
        )
        dataframe["tl_line"] = line
        dataframe["tl_slope"] = slope
        dataframe["tl_touches"] = touch

        # Weekly line, resampled from this same daily frame.
        weekly = (
            dataframe.set_index("date")
            .resample("W-MON", label="left", closed="left")
            .agg({"low": "min", "close": "last"})
            .dropna(subset=["close"])
        )
        w_line, w_slope, w_touch, _ = self._support_line(
            weekly["low"].to_numpy(), float(self.tl_tolerance_1w.value)
        )
        weekly["line"] = w_line
        weekly["slope"] = w_slope
        weekly["touches"] = w_touch

        # completed weeks only
        mapped = weekly[["line", "slope", "touches"]].shift(1).reindex(
            dataframe["date"].to_numpy(), method="ffill"
        )
        dataframe["tlw_line"] = mapped["line"].to_numpy()
        dataframe["tlw_slope"] = mapped["slope"].to_numpy()
        dataframe["tlw_touches"] = mapped["touches"].to_numpy()
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators(dataframe, metadata)

        buf = 1.0 - float(self.tl_break_buffer.value)
        need_rising = bool(self.tl_require_rising.value)

        for tag, lcol, scol in (("d", "tl_line_1d", "tl_slope_1d"),
                                ("w", "tlw_line_1d", "tlw_slope_1d")):
            line = dataframe.get(lcol)
            slope = dataframe.get(scol)
            if line is None or slope is None:
                logger.error("Trendline column %s missing - break exit inactive.", lcol)
                dataframe[f"tl_break_{tag}"] = 0
                continue
            line = line.ffill()
            slope = slope.ffill()
            rising = (slope > 0) if need_rising else (slope == slope)
            dataframe[f"tl_level_{tag}"] = line
            dataframe[f"tl_break_{tag}"] = (
                line.notna() & rising & (dataframe["close"] < line * buf)
            ).astype("int")

        for col in ("tl_break_d", "tl_break_w"):
            dataframe[f"{col}_conf"] = dataframe[col].shift(1).fillna(0)

        return dataframe

    # ------------------------------------------------------------------
    # BREAK EXIT
    # ------------------------------------------------------------------
    def _trendline_exit(self, trade: Trade, week_id: int, broke_d: bool,
                        broke_w: bool, current_exit_rate: float,
                        current_exit_profit: float, min_stake: Optional[float]):
        if not self.tl_exit_enable.value or not (broke_d or broke_w):
            return None
        if self._get_int(trade, "last_tl_exit_week", 0) == week_id:
            return None
        if current_exit_profit < float(self.tl_exit_min_profit.value):
            return None

        # A weekly break outranks a daily one.
        which = "1w" if broke_w else "1d"
        frac = float(
            self.tl_exit_fraction_1w.value if broke_w
            else self.tl_exit_fraction_1d.value
        )

        try:
            amount = float(trade.amount)
            rate = float(current_exit_rate)
        except Exception:
            return None
        if amount <= 0 or rate <= 0:
            return None

        sell_amount = amount * frac
        stake = sell_amount * rate
        remaining = (amount - sell_amount) * rate
        if min_stake is not None and (stake < min_stake or remaining < min_stake):
            return None

        self._set_if_changed(trade, "last_tl_exit_week", week_id)
        logger.info(
            "%s: %s support trendline broken - selling %.0f%% (%.2f %s) "
            "at %.1f%% profit.",
            trade.pair, which, frac * 100, stake, self._quote_currency,
            current_exit_profit * 100,
        )
        return -float(stake), f"tl_break_{week_id}"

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

        exit_ = self._trendline_exit(
            trade=trade, week_id=self._week_id(current_time),
            broke_d=bool(last.get("tl_break_d_conf", 0)),
            broke_w=bool(last.get("tl_break_w_conf", 0)),
            current_exit_rate=current_exit_rate,
            current_exit_profit=current_exit_profit,
            min_stake=min_stake,
        )
        if exit_ is not None:
            return exit_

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
        if order.ft_order_side == trade.exit_side and tag.startswith("tl_break_"):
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
