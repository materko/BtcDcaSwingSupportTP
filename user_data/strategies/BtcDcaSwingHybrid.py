# -*- coding: utf-8 -*-
"""
BtcDcaSwingHybrid
=================

Combines what measured well in the two earlier strategies.

From BtcDcaSwingSupportTP (kept unchanged, it is the skeleton):
  * the unconditional weekly base buy, with catch-up - the single biggest
    reason it holds 6.6x more BTC than the pure level strategy
  * budget/reserve accounting, profit bank, idle-reserve fallback
  * the take-profit overheat conditions and the cycle-high gate, worth
    +35% on the average sale price over selling blind

From BtcSwingSupportResistance:
  * multi-timeframe levels (1h / 4h / 1d / 1w) instead of only the daily
    and weekly swing lows
  * timeframe-weighted sizing, which measured as worth +30% on EXITS

Deliberately NOT taken from it:
  * timeframe filtering on entries. v3 showed it redistributes volume to
    the higher timeframes exactly as designed and still ends up worse,
    because waiting for a "significant" support in an uptrend just means
    buying later and higher. Entries stay frequent and unfiltered.

So: buy often and cheaply, sell rarely and only at levels that matter.

Everything is inherited from BtcDcaSwingSupportTP; only the support-buy
sizing and the take-profit sizing are replaced.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import numpy as np
from pandas import DataFrame, Series

from freqtrade.persistence import Trade
from freqtrade.strategy import BooleanParameter, DecimalParameter, informative

from BtcDcaSwingSupportTP import BtcDcaSwingSupportTP

logger = logging.getLogger(__name__)

# Highest timeframe first.
LEVEL_TIMEFRAMES = ("1w", "1d", "4h", "1h")


class BtcDcaSwingHybrid(BtcDcaSwingSupportTP):
    # The 4h informative is the only new data requirement. 4999 * 4h is
    # ~833 days, which stays comfortably inside the downloaded history.
    startup_candle_count = 4999

    # ------------------------------------------------------------------
    # SUPPORT TRANCHE PER TIMEFRAME (fraction of the reserve)
    # ------------------------------------------------------------------
    sup_w_1h = DecimalParameter(0.02, 0.40, default=0.10, decimals=2, space="buy")
    sup_w_4h = DecimalParameter(0.05, 0.60, default=0.20, decimals=2, space="buy")
    sup_w_1d = DecimalParameter(0.10, 0.80, default=0.35, decimals=2, space="buy")
    sup_w_1w = DecimalParameter(0.20, 1.00, default=0.60, decimals=2, space="buy")

    # How close to a level counts as a touch, and how far past it counts
    # as broken rather than respected.
    level_touch = DecimalParameter(
        0.0005, 0.0300, default=0.005, decimals=4, space="buy", optimize=True
    )
    level_hold = DecimalParameter(
        0.0000, 0.0400, default=0.015, decimals=4, space="buy", optimize=True
    )

    # ------------------------------------------------------------------
    # RESISTANCE BONUS ON THE EXIT SIZE
    # ------------------------------------------------------------------
    # The take-profit trigger stays exactly as it is; this only scales HOW
    # MUCH is sold, according to the timeframe of the resistance being hit.
    res_scale_enable = BooleanParameter(default=True, space="sell", optimize=True)
    res_mult_none = DecimalParameter(
        0.2, 1.0, default=0.60, decimals=2, space="sell", optimize=True
    )
    res_mult_1d = DecimalParameter(
        0.8, 2.0, default=1.30, decimals=2, space="sell", optimize=True
    )
    res_mult_1w = DecimalParameter(
        1.0, 3.0, default=2.00, decimals=2, space="sell", optimize=True
    )

    # ------------------------------------------------------------------
    # LEVELS
    # ------------------------------------------------------------------
    @staticmethod
    def _pivot_high_confirmed(high: Series, left: int, right: int):
        window = left + right + 1
        candidate = high.shift(right)
        return np.where(candidate == high.rolling(window).max(), candidate, np.nan)

    def _add_levels(self, dataframe: DataFrame) -> DataFrame:
        dataframe["sup"] = Series(
            self._pivot_low_confirmed(
                dataframe["low"], self.pivot_left, self.pivot_right
            ),
            index=dataframe.index,
        ).ffill()
        dataframe["res"] = Series(
            self._pivot_high_confirmed(
                dataframe["high"], self.pivot_left, self.pivot_right
            ),
            index=dataframe.index,
        ).ffill()
        return dataframe

    @informative("4h")
    def populate_indicators_4h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return self._add_levels(dataframe)

    @informative("1d")
    def populate_indicators_1d(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Everything the parent computes (SMA200, regimes, weekly lows...)
        dataframe = super().populate_indicators_1d(dataframe, metadata)
        dataframe = self._add_levels(dataframe)

        # Weekly levels resampled from this same daily frame - a real 1w
        # informative with this startup reaches past the epoch and breaks
        # on Windows, see the parent's _weekly_from_daily().
        weekly = (
            dataframe.set_index("date")
            .resample("W-MON", label="left", closed="left")
            .agg({"high": "max", "low": "min", "close": "last"})
            .dropna(subset=["close"])
        )
        weekly["sup"] = Series(
            self._pivot_low_confirmed(weekly["low"], self.pivot_left, self.pivot_right),
            index=weekly.index,
        ).ffill()
        weekly["res"] = Series(
            self._pivot_high_confirmed(
                weekly["high"], self.pivot_left, self.pivot_right
            ),
            index=weekly.index,
        ).ffill()

        # completed weeks only
        confirmed = weekly[["sup", "res"]].shift(1)
        mapped = confirmed.reindex(dataframe["date"].to_numpy(), method="ffill")
        dataframe["sup_w"] = mapped["sup"].to_numpy()
        dataframe["res_w"] = mapped["res"].to_numpy()
        return dataframe

    # ------------------------------------------------------------------
    # INDICATORS
    # ------------------------------------------------------------------
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_indicators(dataframe, metadata)

        base = self._add_levels(dataframe.copy())
        levels = {
            "1h": (base["sup"], base["res"]),
            "4h": (dataframe.get("sup_4h"), dataframe.get("res_4h")),
            "1d": (dataframe.get("sup_1d"), dataframe.get("res_1d")),
            "1w": (dataframe.get("sup_w_1d"), dataframe.get("res_w_1d")),
        }

        touch = self.level_touch.value
        hold = self.level_hold.value
        sup_rank = Series(0, index=dataframe.index, dtype="int64")
        res_rank = Series(0, index=dataframe.index, dtype="int64")

        for rank, tf in enumerate(reversed(LEVEL_TIMEFRAMES), start=1):
            sup, res = levels[tf]
            if sup is not None:
                sup = sup.ffill()
                dataframe[f"lvl_sup_{tf}"] = sup
                hit = (
                    (sup > 0)
                    & (dataframe["low"] <= sup * (1.0 + touch))
                    & (dataframe["close"] >= sup * (1.0 - hold))
                )
                sup_rank = sup_rank.where(~hit, rank)
            if res is not None:
                res = res.ffill()
                dataframe[f"lvl_res_{tf}"] = res
                hit = (
                    (res > 0)
                    & (dataframe["high"] >= res * (1.0 - touch))
                    & (dataframe["close"] <= res * (1.0 + hold))
                )
                res_rank = res_rank.where(~hit, rank)

        dataframe["sup_rank"] = sup_rank
        dataframe["res_rank"] = res_rank

        for col in ("sup_rank", "res_rank"):
            dataframe[f"{col}_conf"] = dataframe[col].shift(1).fillna(0)

        return dataframe

    # ------------------------------------------------------------------
    # SIZING HELPERS
    # ------------------------------------------------------------------
    @staticmethod
    def _tf_of(rank: int) -> str:
        return LEVEL_TIMEFRAMES[len(LEVEL_TIMEFRAMES) - rank]

    def _support_weight(self, tf: str) -> float:
        return float(getattr(self, f"sup_w_{tf}").value)

    def _resistance_multiplier(self, res_rank: int) -> float:
        """Scale the exit size by the timeframe of the resistance hit."""
        if not self.res_scale_enable.value:
            return 1.0
        if res_rank >= 4:
            return float(self.res_mult_1w.value)
        if res_rank == 3:
            return float(self.res_mult_1d.value)
        # 1h/4h resistances measured as noise - they do not earn a bonus.
        return float(self.res_mult_none.value)

    def _take_profit(self, *args, **kwargs):
        """Same trigger as the parent, size scaled by the resistance."""
        res_rank = int(kwargs.pop("res_rank", 0) or 0)
        result = super()._take_profit(*args, **kwargs)
        if result is None:
            return None

        stake, tag = result
        mult = self._resistance_multiplier(res_rank)
        if mult == 1.0:
            return result

        trade: Trade = kwargs.get("trade") or args[0]
        min_stake = kwargs.get("min_stake")
        rate = float(kwargs.get("current_exit_rate") or 0.0)

        scaled = float(stake) * mult                     # stake is negative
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
    # ACCOUNTING
    # ------------------------------------------------------------------
    def order_filled(self, pair: str, trade: Trade, order, current_time: datetime,
                     **kwargs) -> None:
        """The parent only recognises dca_s1_/dca_s2_/dca_idle_ as reserve
        spends. Without this the multi-timeframe support buys would never
        be deducted and the reserve would grow without bound."""
        tag = order.ft_order_tag or ""
        if order.ft_order_side == trade.entry_side and tag.startswith("dca_sup_"):
            spent = self._spent_quote(trade, order)
            self._store_cash(trade, reserve=self._get_reserve(trade) - spent)
            return
        return super().order_filled(pair, trade, order, current_time, **kwargs)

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
        pump = bool(last.get("pump_block_conf", 0))
        stress = bool(last.get("stress_block_conf", 0))
        bounce = bool(last.get("bounce_1h_conf", 0))
        tp_reset = bool(last.get("tp_reset_conf", 0))
        near_high = bool(last.get("near_cycle_high_conf", 0))
        sup_rank = int(last.get("sup_rank_conf", 0) or 0)
        res_rank = int(last.get("res_rank_conf", 0) or 0)
        try:
            dev = float(last.get("dev_sma200_conf", np.nan))
        except Exception:
            dev = float("nan")

        # ---- TP cycle reset (parent semantics) ----
        sold_cycle = self._get_float(trade, "tp_cycle_sold", 0.0)
        if tp_reset and sold_cycle > 0.0:
            self._set_if_changed(trade, "tp_cycle_sold", 0.0)
            sold_cycle = 0.0

        # ---- weekly budget, before anything can starve it ----
        budget = self._weekly_budget(
            trade=trade, current_time=current_time, week_id=week_id,
            pump=pump, min_stake=min_stake, max_stake=max_stake,
        )
        if budget is not None:
            return budget

        reserve = self._get_reserve(trade)

        # ---- take profit, sized by the resistance timeframe ----
        tp = self._take_profit(
            trade=trade, week_id=week_id,
            tp_soft_signal=bool(last.get("tp_soft_signal_conf", 0)),
            tp_hard_signal=bool(last.get("tp_hard_signal_conf", 0)),
            sold_cycle=sold_cycle,
            current_exit_rate=current_exit_rate,
            current_exit_profit=current_exit_profit,
            min_stake=min_stake,
            near_cycle_high=near_high,
            dev_sma200=dev,
            current_time=current_time,
            res_rank=res_rank,
        )
        if tp is not None:
            return tp

        if pump or reserve <= 0:
            return None
        if stress and not bounce:
            return None

        # ---- support buys across every timeframe ----
        if sup_rank > 0:
            tf = self._tf_of(sup_rank)
            if self._get_int(trade, f"last_sup_{tf}", 0) != week_id:
                stake = self._tranche(
                    reserve, self._support_weight(tf), dev, min_stake, max_stake
                )
                if stake > 0:
                    self._set_if_changed(trade, f"last_sup_{tf}", week_id)
                    self._set_if_changed(trade, "last_deploy_week", week_id)
                    return stake, f"dca_sup_{tf}_{week_id}"

        return self._deploy_idle_reserve(
            trade=trade, week_id=week_id, reserve=reserve,
            dev_sma200=dev, min_stake=min_stake, max_stake=max_stake,
        )
