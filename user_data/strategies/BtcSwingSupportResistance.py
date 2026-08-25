# -*- coding: utf-8 -*-
"""
BtcSwingSupportResistance
=========================

Buy at supports, sell at resistances, sized by the timeframe the level
comes from: the higher the timeframe, the more significant the level, so
the bigger the tranche.

    timeframe   support buy (of reserve)   resistance sell (of position)
    1h                 10%                          3%
    4h                 20%                          6%
    1d                 35%                         12%
    1w                 60%                         25%

Levels are confirmed swing pivots (left/right = 2), so a level is only
usable `right` candles after it formed - no lookahead. When several
timeframes are hit at once the HIGHEST one wins; the weights are not
summed, otherwise a cluster would empty the reserve in one order.

Cash flow is the same plan as BtcDcaSwingSupportTP: a fixed weekly
contribution goes into a virtual reserve, and support buys spend from it.
This strategy has no unconditional weekly market buy - it only buys at
levels - so the reserve is the sole source of purchases.

Measured on BTC/USDT 2019-2026 and BTC/EUR, the timeframe idea turns out
to be ASYMMETRIC: weighting exits by timeframe significance is worth a
lot (+30% once low-timeframe resistances are ignored), weighting entries
by it is worth slightly less than nothing. The buy-side knobs therefore
ship switched off - see the notes next to them.

Kept deliberately separate from BtcDcaSwingSupportTP so the two can be
backtested side by side.

IMPORTANT
---------
- Binance SPOT, ONE pair, ONE trade per bot.
- Amounts are in the STAKE (quote) currency; override per config with a
  "btc_dca" block, same as the DCA strategy.
- startup_candle_count is deliberately modest (2000). Freqtrade widens
  each informative by startup_candle_count candles OF THAT TIMEFRAME, and
  a 1w informative with a large startup reaches back past the epoch,
  which makes datetime.fromtimestamp() raise OSError on Windows. 2000
  weeks lands in 1981 - safe - while still giving the weekly pivots all
  the history that exists.
"""

from __future__ import annotations

import logging

from datetime import datetime, timezone
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
from pandas import DataFrame, Series

from freqtrade.persistence import Order, Trade
from freqtrade.strategy import (
    BooleanParameter,
    DecimalParameter,
    IntParameter,
    IStrategy,
    informative,
)

logger = logging.getLogger(__name__)

# Highest timeframe first - the first hit wins.
TIMEFRAMES = ("1w", "1d", "4h", "1h")


class BtcSwingSupportResistance(IStrategy):
    INTERFACE_VERSION = 3
    can_short = False

    timeframe = "1h"
    process_only_new_candles = True
    startup_candle_count = 2000

    use_exit_signal = False
    minimal_roi = {"0": 100.0}
    stoploss = -0.99
    trailing_stop = False

    position_adjustment_enable = True
    max_entry_position_adjustment = 10000

    # ------------------------------------------------------------------
    # WEEKLY CONTRIBUTION
    # ------------------------------------------------------------------
    local_tz_name = "Europe/Vienna"
    buy_weekday_local = 0
    buy_hour_local = 10

    # Everything is contributed to the reserve; there is no unconditional
    # weekly market buy.
    weekly_contribution = 23.0

    # ------------------------------------------------------------------
    # PIVOTS
    # ------------------------------------------------------------------
    pivot_left = 2
    pivot_right = 2

    # How close to the level counts as a touch.
    touch_offset = DecimalParameter(
        0.0005, 0.0300, default=0.005, decimals=4, space="buy", optimize=True
    )
    # A level counts as HELD if the close does not settle beyond it by more
    # than this. Past that it is broken, not respected.
    hold_buffer = DecimalParameter(
        0.0000, 0.0400, default=0.015, decimals=4, space="buy", optimize=True
    )

    # ------------------------------------------------------------------
    # TIMEFRAME WEIGHTS - the whole point of this strategy
    # ------------------------------------------------------------------
    buy_w_1h = DecimalParameter(0.02, 0.40, default=0.10, decimals=2, space="buy")
    buy_w_4h = DecimalParameter(0.05, 0.60, default=0.20, decimals=2, space="buy")
    buy_w_1d = DecimalParameter(0.10, 0.80, default=0.35, decimals=2, space="buy")
    buy_w_1w = DecimalParameter(0.20, 1.00, default=0.60, decimals=2, space="buy")

    # ------------------------------------------------------------------
    # BUY-SIDE FILTERS  (v3)
    # ------------------------------------------------------------------
    # MEASURED (v2): the sell side was fixed but the buy side still had
    # the same disease - 1h and 4h supports made 553 of 666 buys, while
    # the weekly support, which is supposed to carry the largest tranche,
    # spent 465 quote in seven and a half years. Low timeframes drained
    # the reserve before a significant level ever triggered.

    # MEASURED (v3): both levers below DO redistribute volume toward the
    # higher timeframes exactly as designed - the weekly support went from
    # 18 buys / 818 quote to 48 buys / 2,953 quote - and the result got
    # slightly WORSE, on both pairs. Waiting for a "significant" support
    # in an uptrend means buying later and higher: buy VWAP rose from
    # 27,602 to 29,154. Frequent small buys average better.
    #
    # So timeframe significance helps on the SELL side and hurts on the
    # BUY side. Both default to off; kept as hyperopt knobs.

    # Ignore supports below this rank: 1 = 1h, 2 = 4h, 3 = 1d, 4 = 1w.
    buy_min_tf_rank = IntParameter(1, 4, default=1, space="buy", optimize=True)

    # Ammunition floor: a level may only spend the reserve ABOVE this many
    # weeks of contribution, so the weekly support always has something
    # left to deploy. The weekly level itself may spend everything.
    buy_use_reserve_floor = BooleanParameter(
        default=False, space="buy", optimize=True
    )
    buy_floor_weeks_1h = IntParameter(0, 52, default=16, space="buy", optimize=True)
    buy_floor_weeks_4h = IntParameter(0, 52, default=10, space="buy", optimize=True)
    buy_floor_weeks_1d = IntParameter(0, 52, default=4, space="buy", optimize=True)
    buy_floor_weeks_1w = IntParameter(0, 52, default=0, space="buy", optimize=True)

    sell_w_1h = DecimalParameter(0.01, 0.15, default=0.03, decimals=3, space="sell")
    sell_w_4h = DecimalParameter(0.01, 0.25, default=0.06, decimals=3, space="sell")
    sell_w_1d = DecimalParameter(0.02, 0.35, default=0.12, decimals=3, space="sell")
    sell_w_1w = DecimalParameter(0.05, 0.60, default=0.25, decimals=3, space="sell")

    # Only sell at a profit, and never more than this per overheat cycle.
    sell_min_profit = DecimalParameter(
        0.00, 1.00, default=0.15, decimals=2, space="sell", optimize=True
    )
    sell_max_cycle_fraction = DecimalParameter(
        0.10, 1.00, default=0.35, decimals=2, space="sell", optimize=True
    )
    # The cycle re-arms once price has come back down to a support.
    profit_bank_ratio = DecimalParameter(
        0.0, 1.0, default=0.5, decimals=2, space="sell", optimize=True
    )

    # ------------------------------------------------------------------
    # SELL-SIDE FILTERS
    # ------------------------------------------------------------------
    # MEASURED (v1, no filters): frequency beat weight. The 1h and 4h
    # levels fired 553 of 666 buys and 200 of 279 sells, so the timeframe
    # weighting never actually applied - and 279 exits at a VWAP of 27,560
    # against a buy VWAP of 23,925 is churn, not edge. These two filters
    # exist to make the high timeframes matter.

    # Ignore resistances below this rank: 1 = 1h, 2 = 4h, 3 = 1d, 4 = 1w.
    sell_min_tf_rank = IntParameter(1, 4, default=3, space="sell", optimize=True)
    # Only sell when price is near the high of the last N days, so a
    # resistance touch in the middle of a trend is not treated as a top.
    sell_require_cycle_high = BooleanParameter(
        default=True, space="sell", optimize=True
    )
    sell_cycle_high_ratio = DecimalParameter(
        0.60, 1.00, default=0.90, decimals=2, space="sell", optimize=True
    )
    sell_cycle_high_days = IntParameter(
        120, 1095, default=730, space="sell", optimize=True
    )

    plot_config = {
        "main_plot": {
            "sup_1w": {"color": "darkblue"},
            "sup_1d": {"color": "green"},
            "res_1w": {"color": "darkred"},
            "res_1d": {"color": "orange"},
        },
        "subplots": {
            "Levels hit": {
                "buy_tf_rank_conf": {"color": "green"},
                "sell_tf_rank_conf": {"color": "red"},
            }
        },
    }

    # ------------------------------------------------------------------
    # HELPERS
    # ------------------------------------------------------------------
    @staticmethod
    def _week_id(dt: datetime) -> int:
        iso = dt.isocalendar()
        return int(iso.year * 100 + iso.week)

    @staticmethod
    def _pivot_low(low: Series, left: int, right: int):
        window = left + right + 1
        candidate = low.shift(right)
        return np.where(candidate == low.rolling(window).min(), candidate, np.nan)

    @staticmethod
    def _pivot_high(high: Series, left: int, right: int):
        window = left + right + 1
        candidate = high.shift(right)
        return np.where(candidate == high.rolling(window).max(), candidate, np.nan)

    @property
    def _quote(self) -> str:
        return str(self.config.get("stake_currency", "EUR"))

    def _free_stake(self) -> float:
        try:
            return float(self.wallets.get_free(self.config["stake_currency"]))
        except Exception:
            return float("inf")

    @staticmethod
    def _get_float(trade: Trade, key: str, default: float = 0.0) -> float:
        try:
            return float(trade.get_custom_data(key=key, default=default) or default)
        except Exception:
            return default

    @staticmethod
    def _get_int(trade: Trade, key: str, default: int = 0) -> int:
        try:
            return int(trade.get_custom_data(key=key, default=default) or default)
        except Exception:
            return default

    @staticmethod
    def _set_if_changed(trade: Trade, key: str, value) -> None:
        if trade.get_custom_data(key=key, default=None) == value:
            return
        trade.set_custom_data(key=key, value=value)

    @staticmethod
    def _filled_quote(order: Order) -> float:
        try:
            cost = float(order.safe_cost)
            if cost > 0:
                return cost
        except Exception:
            pass
        try:
            return float(order.safe_filled) * float(order.safe_price)
        except Exception:
            return 0.0

    def bot_start(self, **kwargs) -> None:
        if self.config.get("position_stacking", False):
            raise ValueError(
                "BtcSwingSupportResistance requires position_stacking=False."
            )
        cfg = self.config.get("btc_dca") or {}
        total = cfg.get("base_buy", 0.0) + cfg.get("reserve_add", 0.0)
        if total > 0:
            self.weekly_contribution = float(total)
        logger.info(
            "%s weekly contribution: %.2f %s, all of it to the reserve.",
            (self.config.get("exchange", {}).get("pair_whitelist") or ["?"])[0],
            self.weekly_contribution,
            self._quote,
        )

    def _buy_weight(self, tf: str) -> float:
        return float(getattr(self, f"buy_w_{tf}").value)

    def _sell_weight(self, tf: str) -> float:
        return float(getattr(self, f"sell_w_{tf}").value)

    def _reserve_floor(self, tf: str) -> float:
        """Quote that a level of this timeframe must leave untouched."""
        if not self.buy_use_reserve_floor.value:
            return 0.0
        weeks = int(getattr(self, f"buy_floor_weeks_{tf}").value)
        return weeks * float(self.weekly_contribution)

    # ------------------------------------------------------------------
    # INFORMATIVE TIMEFRAMES
    # ------------------------------------------------------------------
    def _levels(self, dataframe: DataFrame) -> DataFrame:
        dataframe["sup"] = Series(
            self._pivot_low(dataframe["low"], self.pivot_left, self.pivot_right),
            index=dataframe.index,
        ).ffill()
        dataframe["res"] = Series(
            self._pivot_high(dataframe["high"], self.pivot_left, self.pivot_right),
            index=dataframe.index,
        ).ffill()
        return dataframe

    @informative("4h")
    def populate_indicators_4h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return self._levels(dataframe)

    @informative("1d")
    def populate_indicators_1d(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = self._levels(dataframe)
        window = max(1, int(self.sell_cycle_high_days.value))
        high = dataframe["close"].rolling(window, min_periods=30).max()
        dataframe["near_high"] = (
            dataframe["close"] >= high * self.sell_cycle_high_ratio.value
        ).astype("int")
        return dataframe

    @informative("1w")
    def populate_indicators_1w(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return self._levels(dataframe)

    # ------------------------------------------------------------------
    # MAIN INDICATORS
    # ------------------------------------------------------------------
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        base = self._levels(dataframe.copy())
        dataframe["sup_1h"] = base["sup"]
        dataframe["res_1h"] = base["res"]

        # The @informative decorator already merged these in as sup_4h,
        # res_1d, ... - carry the last known level forward between merges.
        for tf in ("4h", "1d", "1w"):
            for kind in ("sup", "res"):
                col = f"{kind}_{tf}"
                if col in dataframe.columns:
                    dataframe[col] = dataframe[col].ffill()
                else:
                    logger.error(
                        "Informative column '%s' is missing - %s levels are "
                        "inactive.", col, tf,
                    )
                    dataframe[col] = np.nan

        touch = self.touch_offset.value
        hold = self.hold_buffer.value

        # rank: 4 = weekly level, 1 = hourly level, 0 = nothing hit
        buy_rank = Series(0, index=dataframe.index, dtype="int64")
        sell_rank = Series(0, index=dataframe.index, dtype="int64")

        for rank, tf in enumerate(reversed(TIMEFRAMES), start=1):  # 1h..1w -> 1..4
            sup, res = dataframe.get(f"sup_{tf}"), dataframe.get(f"res_{tf}")

            if sup is not None:
                hit = (
                    (sup > 0)
                    & (dataframe["low"] <= sup * (1.0 + touch))
                    & (dataframe["close"] >= sup * (1.0 - hold))
                )
                dataframe[f"hit_sup_{tf}"] = hit.astype("int")
                buy_rank = buy_rank.where(~hit, rank)

            if res is not None:
                hit = (
                    (res > 0)
                    & (dataframe["high"] >= res * (1.0 - touch))
                    & (dataframe["close"] <= res * (1.0 + hold))
                )
                dataframe[f"hit_res_{tf}"] = hit.astype("int")
                sell_rank = sell_rank.where(~hit, rank)

        dataframe["buy_tf_rank"] = buy_rank
        dataframe["sell_tf_rank"] = sell_rank

        near = dataframe.get("near_high_1d")
        dataframe["near_cycle_high"] = (
            (near.ffill().fillna(1) > 0).astype("int")
            if near is not None
            else Series(1, index=dataframe.index, dtype="int64")
        )

        dt = dataframe["date"]
        if dt.dt.tz is None:
            dt = dt.dt.tz_localize("UTC")
        loc = dt.dt.tz_convert(self.local_tz_name)
        dataframe["weekday_local"] = loc.dt.weekday
        dataframe["hour_local"] = loc.dt.hour

        # Non-repainting: decide on the last CLOSED candle.
        for col in ("buy_tf_rank", "sell_tf_rank", "near_cycle_high"):
            dataframe[f"{col}_conf"] = dataframe[col].shift(1).fillna(0)

        return dataframe

    # ------------------------------------------------------------------
    # ENTRY
    # ------------------------------------------------------------------
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["enter_long"] = 0
        dataframe["enter_tag"] = ""
        slot = (
            (dataframe["weekday_local"] == self.buy_weekday_local)
            & (dataframe["hour_local"] >= self.buy_hour_local)
            & (dataframe["volume"] > 0)
        )
        dataframe.loc[slot, "enter_long"] = 1
        dataframe.loc[slot, "enter_tag"] = "sr_seed"
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        return dataframe

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake,
                            min_stake, max_stake, leverage, entry_tag, side,
                            **kwargs) -> float:
        """Seed the position with one weekly contribution; everything after
        that is level-driven."""
        if entry_tag != "sr_seed":
            return proposed_stake
        stake = min(self.weekly_contribution, max_stake, self._free_stake())
        if min_stake is not None and stake < min_stake:
            return 0.0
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
        buy_rank = int(last.get("buy_tf_rank_conf", 0) or 0)
        sell_rank = int(last.get("sell_tf_rank_conf", 0) or 0)
        near_high = bool(last.get("near_cycle_high_conf", 1))

        # Low-timeframe resistances fire constantly; without these the
        # weighting is decorative.
        if sell_rank < int(self.sell_min_tf_rank.value):
            sell_rank = 0
        if self.sell_require_cycle_high.value and not near_high:
            sell_rank = 0

        # ---------------- weekly contribution, with catch-up ----------------
        when = current_time
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        local = when.astimezone(ZoneInfo(self.local_tz_name))
        past_slot = (local.weekday() > self.buy_weekday_local) or (
            local.weekday() == self.buy_weekday_local
            and local.hour >= self.buy_hour_local
        )
        if past_slot and self._get_int(trade, "last_contrib_week", 0) != week_id:
            reserve = self._get_float(trade, "reserve") + self.weekly_contribution
            self._set_if_changed(trade, "reserve", reserve)
            self._set_if_changed(trade, "last_contrib_week", week_id)

        reserve = self._get_float(trade, "reserve")

        # ---------------- sell at resistance ----------------
        if sell_rank > 0:
            tf = TIMEFRAMES[len(TIMEFRAMES) - sell_rank]
            sold_cycle = self._get_float(trade, "sold_cycle")
            cap = float(self.sell_max_cycle_fraction.value)
            last_sell_week = self._get_int(trade, f"last_sell_{tf}", 0)

            if (
                current_exit_profit >= float(self.sell_min_profit.value)
                and sold_cycle < cap
                and last_sell_week != week_id
            ):
                frac = min(self._sell_weight(tf), cap - sold_cycle)
                amount = float(trade.amount) * frac
                stake = amount * float(current_exit_rate)
                remaining = (float(trade.amount) - amount) * float(current_exit_rate)
                if frac > 0 and (
                    min_stake is None or (stake >= min_stake and remaining >= min_stake)
                ):
                    self._set_if_changed(trade, f"last_sell_{tf}", week_id)
                    self._set_if_changed(trade, "pending_sell_frac", float(frac))
                    logger.info(
                        "%s: %s resistance - selling %.1f%% (%.2f %s) at %.2f%% profit.",
                        trade.pair, tf, frac * 100, stake, self._quote,
                        current_exit_profit * 100,
                    )
                    return -float(stake), f"res_{tf}_{week_id}"

        # ---------------- buy at support ----------------
        if buy_rank < int(self.buy_min_tf_rank.value):
            buy_rank = 0

        if buy_rank > 0 and reserve > 0:
            tf = TIMEFRAMES[len(TIMEFRAMES) - buy_rank]
            spendable = max(0.0, reserve - self._reserve_floor(tf))
            if self._get_int(trade, f"last_buy_{tf}", 0) != week_id and spendable > 0:
                stake = min(
                    reserve * self._buy_weight(tf), spendable, max_stake,
                    self._free_stake(),
                )
                if min_stake is not None and stake < min_stake:
                    stake = min(spendable, max_stake, self._free_stake())
                    if stake < min_stake:
                        stake = 0.0
                if stake > 0:
                    self._set_if_changed(trade, f"last_buy_{tf}", week_id)
                    # A support touch re-arms the sell cycle.
                    self._set_if_changed(trade, "sold_cycle", 0.0)
                    logger.info(
                        "%s: %s support - buying %.2f %s "
                        "(reserve %.2f, spendable %.2f).",
                        trade.pair, tf, stake, self._quote, reserve, spendable,
                    )
                    return float(stake), f"sup_{tf}_{week_id}"

        return None

    # ------------------------------------------------------------------
    # ACCOUNTING
    # ------------------------------------------------------------------
    def order_filled(self, pair: str, trade: Trade, order: Order,
                     current_time: datetime, **kwargs) -> None:
        tag = order.ft_order_tag or ""
        side = order.ft_order_side or ""
        filled = self._filled_quote(order)

        if side == trade.entry_side and tag.startswith("sup_"):
            self._set_if_changed(
                trade, "reserve", max(0.0, self._get_float(trade, "reserve") - filled)
            )
            return

        if side == trade.exit_side and tag.startswith("res_"):
            try:
                fee = float(trade.fee_close or 0.0)
            except Exception:
                fee = 0.0
            net = max(0.0, filled * (1 - max(0.0, fee)))
            bank_share = max(0.0, min(1.0, float(self.profit_bank_ratio.value)))

            self._set_if_changed(
                trade, "profit_bank",
                self._get_float(trade, "profit_bank") + net * bank_share,
            )
            self._set_if_changed(
                trade, "reserve",
                self._get_float(trade, "reserve") + net * (1 - bank_share),
            )
            frac = self._get_float(trade, "pending_sell_frac")
            if frac > 0:
                self._set_if_changed(
                    trade, "sold_cycle",
                    min(float(self.sell_max_cycle_fraction.value),
                        self._get_float(trade, "sold_cycle") + frac),
                )
                self._set_if_changed(trade, "pending_sell_frac", 0.0)
            return
