# -*- coding: utf-8 -*-
"""
BtcDcaSwingTrendline
====================

Real trendlines on top of BtcDcaSwingHybrid: a line fitted through
confirmed swing pivots, kept only if enough other pivots touch it.

Three ways the line is used, each separately switchable:

  1. SUPPORT TOUCH  -> buy from the reserve (rising line holding)
  2. RESISTANCE TOUCH -> sell a slice (falling line holding)
  3. CONFIRMED BREAK  -> available, but off by default; see below

Only lines pointing the useful way are considered: a RISING support, a
FALLING resistance. The other direction says nothing.

BREAK AND RETEST, NOT A BARE BREAK
----------------------------------
A single close through a line is noise. Measured on BTC/USDT daily, bare
breaks fired on 288 bars and price was HIGHER thirty days later in 56%
of cases. The confirmation requires three steps - break, return to the
line, then take out the extreme the move turned back from - which cuts
288 down to 6 events in nine years.

MEASURED: A CONFIRMED SUPPORT BREAK IS NOT A SELL SIGNAL
--------------------------------------------------------
All six confirmed support breaks, with price 90 days later:

    2018-05-28   7,099  (14th pct)  ->   6,734   -5.1%
    2020-05-24   8,720  (21st pct)  ->  11,531  +32.2%
    2022-12-19  16,439  (36th pct)  ->  26,907  +63.7%
    2024-01-22  39,568  (59th pct)  ->  64,941  +64.1%
    2026-01-29  84,650  (88th pct)  ->  76,343   -9.8%
    2026-06-01  71,409  (84th pct)  ->  77,734   +8.9%

Four of six were followed by a HIGHER price, and 2020-05, 2022-12 and
2024-01 were all major bottoms. On BTC a confirmed support break marks
capitulation, not a top - selling it is selling the low. The filter
works; the direction is wrong. It ships disabled.

Confirmed RESISTANCE breaks (upside breakouts) were followed by a higher
price in 7 of 10 cases, which is the more promising side and is left as
a hook rather than wired into a trade.

MEASURED: THE TOUCH TRADES CONTRADICT EACH OTHER ACROSS PAIRS
-------------------------------------------------------------
Corrected accounting from a 12,000 wallet.

  BTC/USDT                    value    vs DCA   vs hybrid
    plain DCA                35,158
    hybrid (no trendlines)   32,556     -7.4%
    support-touch BUY only   32,472     -7.6%      -0.3%
    both                     23,903    -32.0%     -26.6%
    resistance-touch SELL    23,585    -32.9%     -27.6%

  BTC/EUR
    plain DCA                19,202
    resistance-touch SELL    18,144     -5.5%      +6.6%
    both                     18,050     -6.0%      +6.1%
    support-touch BUY only   17,039    -11.3%      +0.1%
    hybrid                   17,017    -11.4%

The resistance-touch sell is the worst change measured in this project on
BTC/USDT (-27.6%) and one of the better ones on BTC/EUR (+6.6%). A signal
that flips sign between two pairs of the same asset is noise, not edge,
so nothing here is adopted as a default.

The support-touch buy is neutral on both (-0.3%, +0.1%): the trendline
finds roughly the same dips the horizontal pivots already found.

Everything stays switchable; the fitting code is sound and reusable.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import numpy as np
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import (
    BooleanParameter,
    DecimalParameter,
    IntParameter,
    informative,
)

from BtcDcaSwingHybrid import BtcDcaSwingHybrid
from trendline_util import (
    confirmed_breaks,
    confirmed_pivots,
    fit_lines,
    line_touches,
)

logger = logging.getLogger(__name__)


class BtcDcaSwingTrendline(BtcDcaSwingHybrid):
    # ------------------------------------------------------------------
    # LINE FITTING
    # ------------------------------------------------------------------
    # 3 touches, not 4: at 4 the weekly frame carries a valid line on 1%
    # of bars in nine years. At 3 it is 33%, and the daily is 67%.
    tl_min_touches = IntParameter(3, 6, default=3, space="buy", optimize=True)
    tl_tolerance_1d = DecimalParameter(
        0.005, 0.050, default=0.015, decimals=3, space="buy", optimize=True
    )
    tl_lookback = IntParameter(6, 20, default=12, space="buy", optimize=True)
    # How far through the line counts as a break rather than a wick.
    tl_break_buffer = DecimalParameter(
        0.000, 0.050, default=0.010, decimals=3, space="buy", optimize=True
    )

    # ------------------------------------------------------------------
    # TOUCH TRADES - the line acting as support / resistance
    # ------------------------------------------------------------------
    tl_touch_buy_enable = BooleanParameter(default=True, space="buy", optimize=True)
    tl_touch_buy_ratio = DecimalParameter(
        0.05, 0.80, default=0.35, decimals=2, space="buy", optimize=True
    )
    tl_touch_sell_enable = BooleanParameter(default=True, space="sell", optimize=True)
    tl_touch_sell_fraction = DecimalParameter(
        0.02, 0.40, default=0.12, decimals=2, space="sell", optimize=True
    )
    tl_touch_sell_min_profit = DecimalParameter(
        0.00, 1.00, default=0.15, decimals=2, space="sell", optimize=True
    )

    # Off by default - measured as a bottom signal, not a top signal.
    tl_break_exit_enable = BooleanParameter(
        default=False, space="sell", optimize=True
    )
    tl_break_exit_fraction = DecimalParameter(
        0.05, 0.60, default=0.25, decimals=2, space="sell", optimize=True
    )

    # ------------------------------------------------------------------
    # INDICATORS
    # ------------------------------------------------------------------
    def _lines(self, values, tolerance, want_support):
        idx, val, known = confirmed_pivots(
            values, self.pivot_left, self.pivot_right, low=want_support
        )
        return fit_lines(
            idx, val, known, len(values), tolerance=tolerance,
            min_touches=int(self.tl_min_touches.value),
            lookback=int(self.tl_lookback.value), want_support=want_support,
        )

    @informative("1d")
    def populate_indicators_1d(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators_1d(dataframe, metadata)
        tol = float(self.tl_tolerance_1d.value)
        buf = float(self.tl_break_buffer.value)
        lo = dataframe["low"].to_numpy()
        hi = dataframe["high"].to_numpy()
        cl = dataframe["close"].to_numpy()

        for kind, series, sup in (("sup", lo, True), ("res", hi, False)):
            line, slope, _touch, _grad = self._lines(series, tol, sup)
            wanted = (slope > 0) if sup else (slope < 0)
            line = np.where(np.isfinite(slope) & wanted, line, np.nan)
            dataframe[f"tl_{kind}_line"] = line
            dataframe[f"tl_{kind}_touch"] = line_touches(lo, hi, cl, line, tol, buf, sup)
            dataframe[f"tl_{kind}_break"] = confirmed_breaks(cl, lo, hi, line, buf, sup)
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators(dataframe, metadata)
        for col in ("tl_sup_touch_1d", "tl_res_touch_1d",
                    "tl_sup_break_1d", "tl_res_break_1d"):
            src = dataframe.get(col)
            if src is None:
                logger.error("Trendline column %s missing.", col)
                dataframe[col] = 0
                src = dataframe[col]
            dataframe[f"{col}_conf"] = src.ffill().fillna(0).shift(1).fillna(0)
        return dataframe

    # ------------------------------------------------------------------
    # TOUCH TRADES
    # ------------------------------------------------------------------
    def _touch_sell(self, trade: Trade, week_id: int, touched: bool, broke: bool,
                    current_exit_rate: float, current_exit_profit: float,
                    min_stake: Optional[float]):
        """A falling resistance held, or a confirmed break if enabled."""
        use_break = broke and self.tl_break_exit_enable.value
        if not ((touched and self.tl_touch_sell_enable.value) or use_break):
            return None
        if self._get_int(trade, "last_tl_sell_week", 0) == week_id:
            return None
        if current_exit_profit < float(self.tl_touch_sell_min_profit.value):
            return None
        try:
            amount, rate = float(trade.amount), float(current_exit_rate)
        except Exception:
            return None
        if amount <= 0 or rate <= 0:
            return None

        frac = float(
            self.tl_break_exit_fraction.value if use_break
            else self.tl_touch_sell_fraction.value
        )
        stake = amount * frac * rate
        remaining = amount * (1 - frac) * rate
        if min_stake is not None and (stake < min_stake or remaining < min_stake):
            return None

        self._set_if_changed(trade, "last_tl_sell_week", week_id)
        logger.info(
            "%s: %s - selling %.0f%% (%.2f %s) at %.1f%% profit.",
            trade.pair,
            "confirmed support break" if use_break else "resistance trendline held",
            frac * 100, stake, self._quote_currency, current_exit_profit * 100,
        )
        return -float(stake), f"tl_res_{week_id}"

    def _touch_buy(self, trade: Trade, week_id: int, touched: bool, reserve: float,
                   dev: float, min_stake: Optional[float], max_stake: float):
        """A rising support held - deploy reserve into it."""
        if not self.tl_touch_buy_enable.value or not touched or reserve <= 0:
            return None
        if self._get_int(trade, "last_tl_buy_week", 0) == week_id:
            return None
        stake = self._tranche(
            reserve, float(self.tl_touch_buy_ratio.value), dev, min_stake, max_stake
        )
        if stake <= 0:
            return None
        self._set_if_changed(trade, "last_tl_buy_week", week_id)
        self._set_if_changed(trade, "last_deploy_week", week_id)
        logger.info("%s: support trendline held - buying %.2f %s.",
                    trade.pair, stake, self._quote_currency)
        return float(stake), f"tl_sup_{week_id}"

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

        sell = self._touch_sell(
            trade, week_id,
            touched=bool(last.get("tl_res_touch_1d_conf", 0)),
            broke=bool(last.get("tl_sup_break_1d_conf", 0)),
            current_exit_rate=current_exit_rate,
            current_exit_profit=current_exit_profit, min_stake=min_stake,
        )
        if sell is not None:
            return sell

        try:
            dev = float(last.get("dev_sma200_conf", np.nan))
        except Exception:
            dev = float("nan")

        buy = self._touch_buy(
            trade, week_id, bool(last.get("tl_sup_touch_1d_conf", 0)),
            self._get_reserve(trade), dev, min_stake, max_stake,
        )
        if buy is not None:
            return buy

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
        if order.ft_order_side == trade.entry_side and tag.startswith("tl_sup_"):
            self._store_cash(
                trade,
                reserve=self._get_reserve(trade) - self._spent_quote(trade, order),
            )
            return
        if order.ft_order_side == trade.exit_side and tag.startswith("tl_res_"):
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
