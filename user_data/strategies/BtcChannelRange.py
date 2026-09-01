# -*- coding: utf-8 -*-
"""
BtcChannelRange
===============

Range trading inside the 1h channel, to the spec:

  * find the channel price is currently inside, on the 1h frame
  * BUY at the lower rail
  * SELL at the upper rail
  * if price drops OUT of the channel and the break is CONFIRMED, buy
    again at the nearest 4h or 1d support, averaging the entry down
  * NEVER sell at a loss

Only the cash plumbing is inherited from BtcDcaSwingHybrid - the weekly
contribution, the reserve accounting, the profit bank and the mirror
file. Its own take-profit and support buying are bypassed entirely;
every decision here is made by the rules above.

The whole weekly contribution goes to the reserve. There is no
unconditional weekly market buy, because in this strategy buying is
supposed to happen at the rail, not on the calendar.

WHAT THE 1h CHANNELS LOOK LIKE  (BTC/USDT 2019-2026, 66,396 bars)
------------------------------------------------------------------
    channels found        55,680
    rails live on         98% of bars
    median width          5.0%
    median span           72 bars (3 days)
    lower-rail touches    15,793
    upper-rail touches    10,049

Two things follow from those numbers and both shape the design.

The channel is a SHORT-TERM structure - three days wide and 5% tall. The
round trip a perfect rail-to-rail trade captures is therefore about 5%,
against 0.2% of fees, so the edge per trade is thin and the trade count
has to stay low or fees eat it.

And 15,793 lower-rail touches is roughly one every four days. Acting on
each would be pure churn - every high-frequency variant measured in this
project lost to doing nothing. Hence `cooldown_hours`, which is the
single most important parameter here, not a detail.

NEVER SELL AT A LOSS
--------------------
`sell_min_profit` gates every exit and defaults to +0.5%, which is fees
plus a margin rather than zero, so a "flat" sale cannot quietly be a
losing one. The consequence is worth stating plainly: in a sustained
decline the strategy simply stops selling and keeps averaging down. That
is what the rule asks for, and it means drawdown is not bounded by the
exit logic - only by how far price falls.

MEASURED: THE FIRST VERSION SOLD ITSELF OUT OF BITCOIN
------------------------------------------------------
Correct accounting (wallet - buys + sells + BTC x price), BTC/USDT
2019-2026, 12,000 wallet:

    variant                              sells      BTC     value   vs DCA
    plain weekly DCA                         0   0.5316    35,158        -
    first version                          345   0.0161    13,438   -61.8%
    + no profit bank                       233   0.4067    27,314   -22.3%
    + sell only above +10%                 114   0.4408    29,464   -16.2%
    + 6% slice, 50% buy tranche (default)  183   0.4851    32,241    -8.3%
    + 4% slice, sell above +20%            159   0.5003    33,198    -5.6%

Freqtrade reported +12.33% for the first version and it was not lying:
every one of those 345 sales was profitable, so "never sell at a loss"
held exactly as specified. It still ended with 3% of the BTC that doing
nothing would have held, because profitable sales were not the same
thing as a good outcome.

Two causes, and the first was a design error inherited from the parent:
half of every sale was banked as permanent cash, so over hundreds of
trades capital leaked out of BTC and never came back. That is fixed in
bot_start. The second is structural - a 15% slice taken 345 times cuts
the position faster than a capped reserve can rebuild it.

THE TUNING IS MONOTONE, AND IT POINTS AT DOING NOTHING
-------------------------------------------------------
Read the table downwards. Every step that sells LESS - fewer sales, a
thinner slice, a higher profit gate - improves the result and ends with
more BTC. The ordering is perfect over five variants, and extending it
converges on the row at the top, which sells nothing at all.

Over eight one-year windows, 2,000 wallet, the default settings:

    window     BTC move  sells  strategy  plain DCA    edge
    2019          +94%      38     2,138      2,193   -2.5%
    2020         +303%      50     4,255      4,625   -8.0%
    2021          +59%      36     2,013      2,027   -0.7%
    2022          -65%       4     1,550      1,542   +0.5%
    2023         +156%      44     2,679      2,728   -1.8%
    2024         +120%      36     2,599      2,677   -2.9%
    2025           -7%      18     1,835      1,828   +0.4%
    last 12m      -46%       0     1,678      1,676   +0.1%
    sum                          18,747     19,296   -2.8%

The sign of the edge tracks the sign of the year exactly: it loses in
all five up years and wins in all three down ones, and the size of the
loss tracks the size of the rally (-8.0% in the +303% year). This is not
a tuning artefact, it is what selling into strength does to an asset
that rose 15x over the period.

Where it genuinely helps is flat and falling markets - and there the
help is +0.1% to +0.5% on a 2,000 wallet, which is noise. Shipped with
the measured settings and documented as a negative, like everything
else in this project that was tested honestly.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import numpy as np
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import BooleanParameter, DecimalParameter, IntParameter

from BtcDcaSwingHybrid import BtcDcaSwingHybrid
from trendline_util import channel_rails, confirmed_breaks, fit_channels

logger = logging.getLogger(__name__)


class BtcChannelRange(BtcDcaSwingHybrid):
    # ------------------------------------------------------------------
    # CHANNEL ON THE BASE (1h) FRAME
    # ------------------------------------------------------------------
    cr_tolerance = DecimalParameter(
        0.010, 0.050, default=0.020, decimals=3, space="buy", optimize=True
    )
    cr_touch = DecimalParameter(
        0.002, 0.030, default=0.005, decimals=3, space="buy", optimize=True
    )
    cr_break_buffer = DecimalParameter(
        0.005, 0.040, default=0.010, decimals=3, space="buy", optimize=True
    )
    # A channel narrower than this cannot pay for the round trip in fees.
    cr_min_width = DecimalParameter(
        0.010, 0.150, default=0.030, decimals=3, space="buy", optimize=True
    )

    # ------------------------------------------------------------------
    # RANGE TRADES
    # ------------------------------------------------------------------
    # 0.30 measured worse than 0.50: a bigger tranche keeps the reserve
    # working instead of dribbling it in over months.
    cr_buy_ratio = DecimalParameter(
        0.05, 0.80, default=0.50, decimals=2, space="buy", optimize=True
    )
    # 0.15 cut the position 345 times and ended with 3% of the BTC plain
    # DCA held. A thin slice is what makes the exits survivable.
    cr_sell_fraction = DecimalParameter(
        0.02, 0.50, default=0.06, decimals=2, space="sell", optimize=True
    )
    # NEVER SELL AT A LOSS. +0.5% is fees plus a margin and satisfies the
    # rule literally, but it fires on noise; +10% measured far better and
    # still never sells at a loss.
    cr_sell_min_profit = DecimalParameter(
        0.000, 0.400, default=0.100, decimals=3, space="sell", optimize=True
    )
    # 15,793 lower-rail touches in 7.5 years: without this it is churn.
    cr_cooldown_hours = IntParameter(6, 336, default=48, space="buy", optimize=True)

    # ------------------------------------------------------------------
    # AVERAGING DOWN AFTER A CONFIRMED BREAK
    # ------------------------------------------------------------------
    cr_rebuy_enable = BooleanParameter(default=True, space="buy", optimize=True)
    # A bigger tranche than a normal rail buy - this is the discount.
    cr_rebuy_ratio_4h = DecimalParameter(
        0.10, 0.90, default=0.40, decimals=2, space="buy", optimize=True
    )
    cr_rebuy_ratio_1d = DecimalParameter(
        0.15, 1.00, default=0.60, decimals=2, space="buy", optimize=True
    )
    # How long the break stays actionable while waiting for the support.
    cr_rebuy_window_hours = IntParameter(
        24, 720, default=240, space="buy", optimize=True
    )

    # ------------------------------------------------------------------
    # SETUP
    # ------------------------------------------------------------------
    def bot_start(self, **kwargs) -> None:
        super().bot_start(**kwargs)
        # Everything goes to the reserve: buying happens at the rail, not
        # on the calendar. _weekly_budget() routes the whole contribution
        # to the reserve when the base buy cannot clear min_stake.
        total = self.base_buy_normal + self.reserve_add
        self.base_buy_normal = 0.0
        self.base_buy_pump = 0.0
        self.reserve_add = total

        # The parent banks half of every sale as permanent cash. That is
        # right for a cycle strategy that sells a few times; here it sells
        # hundreds of times, so the bank drained the position into dead
        # cash and never bought back. Measured: 13,438 with the bank
        # against 27,314 without it, same rules otherwise. Everything a
        # range trade earns goes back to the reserve to be redeployed at
        # the next lower rail.
        self.tp_profit_bank_ratio.value = 0.0
        logger.info(
            "%s channel range: whole %.2f %s weekly contribution goes to the "
            "reserve, cooldown %dh, never selling below +%.1f%%.",
            (self.config.get("exchange", {}).get("pair_whitelist") or ["?"])[0],
            total, self._quote_currency, int(self.cr_cooldown_hours.value),
            float(self.cr_sell_min_profit.value) * 100,
        )

    def custom_stake_amount(self, pair, current_time, current_rate, proposed_stake,
                            min_stake, max_stake, leverage, entry_tag, side,
                            **kwargs) -> float:
        """Seed the position with one weekly contribution.

        The parent sizes the opening buy from base_buy_normal, which
        bot_start() zeroes here so that nothing is bought on the calendar.
        Without this override that zero also kills the OPENING trade and
        the strategy never holds anything at all.
        """
        if entry_tag != "initial_monday":
            return proposed_stake
        stake = min(self.weekly_budget, max_stake, self._free_stake())
        if min_stake is not None and stake < min_stake:
            return 0.0
        return float(stake)

    # ------------------------------------------------------------------
    # INDICATORS
    # ------------------------------------------------------------------
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # The parent supplies dev_sma200 and the 4h / 1d pivot supports
        # (lvl_sup_4h, lvl_sup_1d) that the rebuy leans on.
        dataframe = super().populate_indicators(dataframe, metadata)

        lo = dataframe["low"].to_numpy()
        hi = dataframe["high"].to_numpy()
        cl = dataframe["close"].to_numpy()

        chans = fit_channels(
            lo, hi, cl, left=self.pivot_left, right=self.pivot_right,
            tolerance=float(self.cr_tolerance.value), min_touches=2,
            lookback=10, max_extend=90,
        )
        lower, upper = channel_rails(chans, len(cl))

        # Discard channels too narrow to cover the round trip.
        with np.errstate(invalid="ignore"):
            mid = (upper + lower) / 2
            width = np.where(mid > 0, (upper - lower) / mid, np.nan)
        too_thin = ~(width >= float(self.cr_min_width.value))
        lower = np.where(too_thin, np.nan, lower)
        upper = np.where(too_thin, np.nan, upper)

        tol = float(self.cr_touch.value)
        dataframe["cr_lo"] = lower
        dataframe["cr_hi"] = upper
        dataframe["cr_width"] = width
        dataframe["cr_at_low"] = (
            np.isfinite(lower) & (lo <= lower * (1 + tol)) & (cl >= lower * (1 - tol))
        ).astype("int")
        dataframe["cr_at_high"] = (
            np.isfinite(upper) & (hi >= upper * (1 - tol)) & (cl <= upper * (1 + tol))
        ).astype("int")
        dataframe["cr_break"] = confirmed_breaks(
            cl, lo, hi, lower, float(self.cr_break_buffer.value), True
        )

        # Nearest 4h / 1d support touches, for the averaging-down leg.
        for tf in ("4h", "1d"):
            lvl = dataframe.get(f"lvl_sup_{tf}")
            if lvl is None:
                logger.error("lvl_sup_%s missing - rebuy on %s is inactive.", tf, tf)
                dataframe[f"cr_sup_{tf}"] = 0
                continue
            lvl = lvl.ffill()
            dataframe[f"cr_sup_{tf}"] = (
                (lvl > 0)
                & (dataframe["low"] <= lvl * (1 + tol))
                & (dataframe["close"] >= lvl * (1 - self.level_hold.value))
            ).astype("int")

        for col in ("cr_at_low", "cr_at_high", "cr_break", "cr_sup_4h", "cr_sup_1d"):
            dataframe[f"{col}_conf"] = dataframe[col].shift(1).fillna(0)
        return dataframe

    # ------------------------------------------------------------------
    # HELPERS
    # ------------------------------------------------------------------
    @staticmethod
    def _epoch_hours(when: datetime) -> int:
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return int(when.timestamp() // 3600)

    def _cooled(self, trade: Trade, key: str, now: datetime, hours: int) -> bool:
        last = self._get_int(trade, key, 0)
        return last == 0 or (self._epoch_hours(now) - last) >= hours

    def _stamp(self, trade: Trade, key: str, now: datetime) -> None:
        self._set_if_changed(trade, key, self._epoch_hours(now))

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

        # ---- weekly contribution, straight into the reserve ----
        budget = self._weekly_budget(
            trade=trade, current_time=current_time,
            week_id=self._week_id(current_time), pump=False,
            min_stake=min_stake, max_stake=max_stake,
        )
        if budget is not None:
            return budget

        reserve = self._get_reserve(trade)
        try:
            dev = float(last.get("dev_sma200_conf", np.nan))
        except Exception:
            dev = float("nan")
        cooldown = int(self.cr_cooldown_hours.value)

        # ---- SELL at the upper rail, never at a loss ----
        if (bool(last.get("cr_at_high_conf", 0))
                and current_exit_profit >= float(self.cr_sell_min_profit.value)
                and self._cooled(trade, "cr_last_sell", current_time, cooldown)):
            amount = float(trade.amount)
            rate = float(current_exit_rate or 0.0)
            frac = float(self.cr_sell_fraction.value)
            if amount > 0 and rate > 0:
                stake = amount * frac * rate
                rest = amount * (1 - frac) * rate
                if min_stake is None or (stake >= min_stake and rest >= min_stake):
                    self._stamp(trade, "cr_last_sell", current_time)
                    logger.info(
                        "%s: upper rail at +%.1f%% profit - selling %.0f%% (%.2f %s).",
                        trade.pair, current_exit_profit * 100, frac * 100,
                        stake, self._quote_currency,
                    )
                    return -float(stake), f"cr_hi_{self._week_id(current_time)}"

        if reserve <= 0:
            return None

        # ---- a confirmed break arms the averaging-down leg ----
        if self.cr_rebuy_enable.value and bool(last.get("cr_break_conf", 0)):
            self._stamp(trade, "cr_break_at", current_time)

        armed_at = self._get_int(trade, "cr_break_at", 0)
        armed = armed_at > 0 and (
            self._epoch_hours(current_time) - armed_at
            <= int(self.cr_rebuy_window_hours.value)
        )

        # ---- rebuy at the nearest higher-timeframe support ----
        if armed and self._cooled(trade, "cr_last_rebuy", current_time, cooldown):
            for tf, ratio in (("1d", self.cr_rebuy_ratio_1d),
                              ("4h", self.cr_rebuy_ratio_4h)):
                if not bool(last.get(f"cr_sup_{tf}_conf", 0)):
                    continue
                stake = self._tranche(
                    reserve, float(ratio.value), dev, min_stake, max_stake
                )
                if stake > 0:
                    self._stamp(trade, "cr_last_rebuy", current_time)
                    self._set_if_changed(trade, "cr_break_at", 0)
                    logger.info(
                        "%s: broke the channel, averaging down at the %s support "
                        "- buying %.2f %s.",
                        trade.pair, tf, stake, self._quote_currency,
                    )
                    return float(stake), f"cr_re{tf}_{self._week_id(current_time)}"

        # ---- BUY at the lower rail ----
        if (bool(last.get("cr_at_low_conf", 0))
                and self._cooled(trade, "cr_last_buy", current_time, cooldown)):
            stake = self._tranche(
                reserve, float(self.cr_buy_ratio.value), dev, min_stake, max_stake
            )
            if stake > 0:
                self._stamp(trade, "cr_last_buy", current_time)
                logger.info("%s: lower rail - buying %.2f %s.",
                            trade.pair, stake, self._quote_currency)
                return float(stake), f"cr_lo_{self._week_id(current_time)}"

        return None

    # ------------------------------------------------------------------
    # ACCOUNTING
    # ------------------------------------------------------------------
    def order_filled(self, pair: str, trade: Trade, order, current_time: datetime,
                     **kwargs) -> None:
        tag = order.ft_order_tag or ""
        if order.ft_order_side == trade.entry_side and (
            tag.startswith("cr_lo_") or tag.startswith("cr_re")
        ):
            self._store_cash(
                trade,
                reserve=self._get_reserve(trade) - self._spent_quote(trade, order),
            )
            return
        if order.ft_order_side == trade.exit_side and tag.startswith("cr_hi_"):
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
