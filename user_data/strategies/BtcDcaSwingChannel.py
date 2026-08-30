# -*- coding: utf-8 -*-
"""
BtcDcaSwingChannel
==================

Uses the channel three ways, each separately switchable:

  1. LOWER RAIL TOUCH   -> deploy reserve  (buy the dip in structure)
  2. UPPER RAIL TOUCH   -> sell a slice    (sell into strength)
  3. CONFIRMED BREAK of the lower rail -> exit

Rails come from fit_channels(): one gradient, two parallel rails, price
contained between them. A channel is only used from the bar it was
confirmed on - the anchor sits in the past and using it would import
hindsight.

Fitted on the 4h frame, not the daily. On daily the confirmation is so
strict that it produced ONE downside event in eight years, which settles
nothing. 4h gives 14,762 channels and a sample worth reading.

WHY THE BREAK IS CONFIRMED, NOT BARE
------------------------------------
A bare close through a rail is noise. The confirmation needs three steps:
break the rail, come back to it, then take out the extreme the move
turned back from.

That distinction finally flips the sign the right way. Forward return
against the base rate on the same sample:

4h confirmed breaks, excess over the base rate on the same sample:

                              n     30d      90d
      BTC/USDT  lower DOWN   71   -3.3%   -10.3%
      BTC/USDT  upper UP     56   +3.1%   +11.0%
      BTC/EUR   lower DOWN   58   -1.7%    -4.4%
      BTC/EUR   upper UP     42   +1.1%    +2.4%

Both pairs, both directions, the sign the theory predicts, on samples of
42-71. Every earlier break signal in this project measured as a BOTTOM
marker; this is the first that behaves like a top, and the first to agree
across pairs at a readable sample size.

AND YET THE BACKTEST LOSES BADLY
--------------------------------
Corrected accounting, 12,000 wallet, BTC/USDT 2019-2026:

    plain DCA (never sells)   35,158
    BtcDcaSwingHybrid         32,556    -7.4%
    confirmed break only      21,210   -39.7%
    rails only                18,223   -48.2%
    both                      17,182   -51.1%

BTC/EUR agrees: 14,788 against 19,202 for plain DCA.

The right sign is not the same thing as a profitable rule, and this is
the clearest example of the gap in the whole project. -3.3% excess at 30
days is real but tiny next to BTC's volatility, while the ACTION taken on
it is large and frequent: 28 confirmed breaks each selling 35% of the
position, and 242 rail buys against 107 rail sells. Compounded over seven
years that liquidates the stack repeatedly into an asset that rose 15x,
and the fee drag rides on top.

The lesson generalises: a forward-return probe measures whether a signal
predicts direction. It says nothing about position sizing, how much is
given up, or what being out of the market costs - and those decide the
result. Nothing here is adopted; the whole strategy ships as a measured
negative.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import numpy as np
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import BooleanParameter, DecimalParameter, informative

from BtcDcaSwingHybrid import BtcDcaSwingHybrid
from trendline_util import channel_rails, confirmed_breaks, fit_channels

logger = logging.getLogger(__name__)


class BtcDcaSwingChannel(BtcDcaSwingHybrid):
    # ------------------------------------------------------------------
    # CHANNEL FITTING
    # ------------------------------------------------------------------
    ch_tolerance = DecimalParameter(
        0.010, 0.050, default=0.020, decimals=3, space="buy", optimize=True
    )
    ch_touch = DecimalParameter(
        0.005, 0.040, default=0.020, decimals=3, space="buy", optimize=True
    )
    ch_break_buffer = DecimalParameter(
        0.005, 0.040, default=0.010, decimals=3, space="buy", optimize=True
    )

    # ------------------------------------------------------------------
    # THE THREE USES
    # ------------------------------------------------------------------
    ch_buy_enable = BooleanParameter(default=True, space="buy", optimize=True)
    ch_buy_ratio = DecimalParameter(
        0.05, 0.80, default=0.35, decimals=2, space="buy", optimize=True
    )

    ch_sell_enable = BooleanParameter(default=True, space="sell", optimize=True)
    ch_sell_fraction = DecimalParameter(
        0.02, 0.40, default=0.12, decimals=2, space="sell", optimize=True
    )
    ch_sell_min_profit = DecimalParameter(
        0.00, 1.00, default=0.15, decimals=2, space="sell", optimize=True
    )

    ch_break_enable = BooleanParameter(default=True, space="sell", optimize=True)
    ch_break_fraction = DecimalParameter(
        0.10, 0.80, default=0.35, decimals=2, space="sell", optimize=True
    )
    ch_break_min_profit = DecimalParameter(
        0.00, 1.00, default=0.00, decimals=2, space="sell", optimize=True
    )

    # ------------------------------------------------------------------
    # INDICATORS
    # ------------------------------------------------------------------
    @informative("4h")
    def populate_indicators_4h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators_4h(dataframe, metadata)
        lo = dataframe["low"].to_numpy()
        hi = dataframe["high"].to_numpy()
        cl = dataframe["close"].to_numpy()

        chans = fit_channels(
            lo, hi, cl, left=self.pivot_left, right=self.pivot_right,
            tolerance=float(self.ch_tolerance.value), min_touches=2,
            lookback=10, max_extend=90,
        )
        lower, upper = channel_rails(chans, len(cl))
        tol = float(self.ch_touch.value)
        buf = float(self.ch_break_buffer.value)

        dataframe["ch_lo"] = lower
        dataframe["ch_hi"] = upper
        dataframe["ch_lo_touch"] = (
            np.isfinite(lower) & (lo <= lower * (1 + tol)) & (cl >= lower * (1 - tol))
        ).astype("int")
        dataframe["ch_hi_touch"] = (
            np.isfinite(upper) & (hi >= upper * (1 - tol)) & (cl <= upper * (1 + tol))
        ).astype("int")
        dataframe["ch_lo_break"] = confirmed_breaks(cl, lo, hi, lower, buf, True)
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators(dataframe, metadata)
        for col in ("ch_lo_touch_4h", "ch_hi_touch_4h", "ch_lo_break_4h"):
            src = dataframe.get(col)
            if src is None:
                logger.error("Channel column %s missing.", col)
                dataframe[col] = 0
                src = dataframe[col]
            dataframe[f"{col}_conf"] = src.ffill().fillna(0).shift(1).fillna(0)
        return dataframe

    # ------------------------------------------------------------------
    # HELPERS
    # ------------------------------------------------------------------
    def _sell_slice(self, trade: Trade, frac: float, rate: float,
                    min_stake: Optional[float]):
        try:
            amount = float(trade.amount)
        except Exception:
            return None
        if amount <= 0 or rate <= 0 or frac <= 0:
            return None
        stake = amount * frac * rate
        rest = amount * (1 - frac) * rate
        if min_stake is not None and (stake < min_stake or rest < min_stake):
            return None
        return float(stake)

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
        rate = float(current_exit_rate or 0.0)

        # ---- confirmed break of the lower rail: structure gave way ----
        if (self.ch_break_enable.value
                and bool(last.get("ch_lo_break_4h_conf", 0))
                and self._get_int(trade, "last_ch_break_week", 0) != week_id
                and current_exit_profit >= float(self.ch_break_min_profit.value)):
            stake = self._sell_slice(
                trade, float(self.ch_break_fraction.value), rate, min_stake
            )
            if stake:
                self._set_if_changed(trade, "last_ch_break_week", week_id)
                logger.info(
                    "%s: confirmed break below the channel - selling %.0f%% (%.2f %s).",
                    trade.pair, float(self.ch_break_fraction.value) * 100,
                    stake, self._quote_currency,
                )
                return -stake, f"ch_brk_{week_id}"

        # ---- upper rail: sell into strength ----
        if (self.ch_sell_enable.value
                and bool(last.get("ch_hi_touch_4h_conf", 0))
                and self._get_int(trade, "last_ch_sell_week", 0) != week_id
                and current_exit_profit >= float(self.ch_sell_min_profit.value)):
            stake = self._sell_slice(
                trade, float(self.ch_sell_fraction.value), rate, min_stake
            )
            if stake:
                self._set_if_changed(trade, "last_ch_sell_week", week_id)
                logger.info("%s: upper channel rail - selling %.2f %s.",
                            trade.pair, stake, self._quote_currency)
                return -stake, f"ch_hi_{week_id}"

        # ---- lower rail: deploy reserve ----
        reserve = self._get_reserve(trade)
        if (self.ch_buy_enable.value
                and bool(last.get("ch_lo_touch_4h_conf", 0))
                and reserve > 0
                and self._get_int(trade, "last_ch_buy_week", 0) != week_id):
            try:
                dev = float(last.get("dev_sma200_conf", np.nan))
            except Exception:
                dev = float("nan")
            stake = self._tranche(
                reserve, float(self.ch_buy_ratio.value), dev, min_stake, max_stake
            )
            if stake > 0:
                self._set_if_changed(trade, "last_ch_buy_week", week_id)
                self._set_if_changed(trade, "last_deploy_week", week_id)
                logger.info("%s: lower channel rail - buying %.2f %s.",
                            trade.pair, stake, self._quote_currency)
                return float(stake), f"ch_lo_{week_id}"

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
        if order.ft_order_side == trade.entry_side and tag.startswith("ch_lo_"):
            self._store_cash(
                trade,
                reserve=self._get_reserve(trade) - self._spent_quote(trade, order),
            )
            return
        if order.ft_order_side == trade.exit_side and (
            tag.startswith("ch_hi_") or tag.startswith("ch_brk_")
        ):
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
