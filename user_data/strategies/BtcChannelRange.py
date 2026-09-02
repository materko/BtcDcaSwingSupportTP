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

NOTE: every row below was measured BEFORE the exit-sizing bug was found
(see _exit_stake in the parent). Partial exits were sold as a fraction
of current VALUE rather than of the cost basis, so each one released
fraction x (1 + profit) of the position instead of fraction. Re-measured
with the fix, the default settings finish at 32,745 rather than 32,241,
-6.9% against plain DCA rather than -8.3%. The ordering of the variants
and every conclusion drawn from it are unchanged - the error inflated
how much was sold, which made selling look worse than it was, and
selling still measures negative after the correction.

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

SIZING FROM THE WALLET, AND THE THREE-TRANCHE LADDER
-----------------------------------------------------
Two ways to stop sizing off the reserve, both off by default because
both change what is being measured.

cr_wallet_ratio sizes every buy as a fraction of the wallet - of the
cash still free, or of the starting balance if cr_wallet_fixed is set.
cr_ladder_enable splits the wallet into cr_ladder_max_buys equal
tranches and makes no more buys than that: the first fires on an
ordinary rail touch, the rest only once the position is underwater by
cr_ladder_drawdown per tranche already taken.

BEWARE WHAT THESE NUMBERS ACTUALLY MEASURE
-------------------------------------------
Sizing off the wallet puts capital into the market years earlier than a
weekly contribution does. Over 2019-2026 BTC/USDT rose 16x, so pace
alone dominates anything the channel signal contributes:

    plain weekly DCA (deploys 10,270 of 12,000 over 7.5y)     35,158
    lump sum on day one                                      203,740

Against the DCA row, wallet sizing looks spectacular - +619% for the
fixed 30% variant. Against the lump-sum row it is ordinary. Neither
comparison says anything about the signal, which is why
scripts/no-sell-twin.py exists: it replays a variant's OWN buys, at its
own times and sizes, funded by the same wallet, and never sells.

    variant             sells  strategy   no-sell twin   selling
    reserve-sized         183    32,241        72,910*    -55.8%
    5% of free cash       220    96,522       182,777*    -47.2%
    10% of free cash      200   124,191       203,638*    -39.0%
    30% of free cash      184   173,662       212,147*    -18.1%
    30% fixed             228   252,887       212,378*    +19.1%
    ladder, 3 x 33%        43    13,971        78,052     -82.1%
    ladder, no selling      5    54,206        78,052     -30.6%

    * the twin ran out of cash: those buys were only affordable because
      the strategy sold first, so the twin cannot make all of them and
      its value is an upper bound.

Every row but one says the same thing the rest of this project says:
the selling destroys value. The exception, 30% fixed at +19.1%, did NOT
replicate - on BTC/EUR the same settings measured -1.2% against their
twin and finished below a lump sum (65,116 against 70,186). One pair,
one path, not an edge.

THE LADDER NEEDS A DRAWDOWN THAT NEVER CAME
--------------------------------------------
Over the full cycle the ladder spent one tranche and sat on the other
two for 7.5 years. Rung 1 filled on 2019-01-16 at 3,577 and price never
came back more than 6% below that, so a gate at -15% could not fire.
That is not a defect in the rules, it is what an entry at the start of a
16x advance does to any averaging-down reserve.

Over one-year windows the ladder behaves as designed - three rungs in
2022 and in the last twelve months, one in the quiet bull years - and
the result is still governed by direction, not by the averaging:

    window     BTC move  rungs  ladder+sell  ladder+hold  plain DCA
    2019          +94%      1         2,322        2,687      2,193
    2020         +303%      2         2,483        6,390      4,625
    2021          +59%      1         2,362        2,334      2,027
    2022          -65%      3         1,016          893      1,542
    2023         +156%      1         2,329        3,046      2,728
    2024         +120%      1         2,324        2,805      2,677
    2025           -7%      2         2,205        1,913      1,828
    last 12m      -46%      3         1,337        1,337      1,676
    sum                              16,378       21,405     19,296
                                      -15.1%       +10.9%          -

Holding beats selling by 5,027 on a 2,000 wallet, which is the same
finding again. And the ladder's +10.9% over DCA is not skill: it wins
biggest in the biggest up year (+38% in the +303% one) and loses worst
in the down years (-42% in 2022), because being invested earlier is a
bet on direction. The three rungs fired exactly in the two years the
strategy did worst - averaging down made a losing entry cheaper, it did
not make it a winning one.

ONE BUY OF THE WHOLE WALLET, AND A STOP ON THE BROKEN TUNNEL
-------------------------------------------------------------
cr_stop_enable exits on a CONFIRMED break out of the channel - break the
rail, return to it, take out the extreme the move turned back from. It
is the one rule in this file that sells at a loss, and it is exempt from
cr_sell_min_profit on purpose: a stop that waits for profit is not a
stop. Turning it on retires "never sell at a loss"; the two cannot both
hold.

Set with a single tranche of the whole wallet (cr_ladder_tranche 1.0,
cr_ladder_max_buys 1) the strategy is fully in or fully out: buy the
lower rail with everything, stop out when the tunnel gives way, buy back
in at the next rail.

    BTC/USDT 2019-2026, 12,000 wallet
    plain weekly DCA                           35,158
    one buy + stop, 199 stops                  44,130   +25.5% vs DCA
    the same entries, never stopping out      202,267

It beats weekly DCA by a quarter, and that is the misleading number. Its
own no-sell twin - identical entries, identical capital, no stops -
finishes at 202,267. The stop cost 158,000, or -78.2%.

That is what the signal measured before this was built. Forward return
after a confirmed downside break, BTC/USDT 4h: +0.1% at 30 days, +3.2%
at 90. Price rises after the trigger. A stop on a bottom marker sells
the bottom and buys back higher, 199 times.

AND IT MAKES THE DOWN YEARS WORSE, WHICH IS THE POINT OF A STOP
---------------------------------------------------------------
    window     BTC move  stops  strategy  plain DCA     edge
    2019          +94%      22     3,834      2,193   +74.9%
    2020         +303%      11     5,201      4,625   +12.5%
    2021          +59%      40     1,166      2,027   -42.5%
    2022          -65%      27       619      1,542   -59.9%
    2023         +156%      17     3,749      2,728   +37.4%
    2024         +120%      26     3,715      2,677   +38.8%
    2025           -7%      38     1,516      1,828   -17.1%
    last 12m      -46%      33     1,080      1,676   -35.6%
    sum                           20,880     19,296    +8.2%

The sum is positive and it is worth nothing. A stop exists to limit the
damage in a falling market, and in the two worst years this one turned
-65% into -69.6% and -46% into -46.7%, finishing 59.9% and 35.6% BELOW
plain DCA. It fires most exactly where it helps least - 40 stops in
2021, 38 in 2025, 33 in the last twelve months - because a choppy market
breaks a 1h channel constantly, and every break is a round trip paying
fees into a whipsaw.

Where it wins is the clean trends, 2019 and 2023-2024, where it is
simply fully invested and rarely triggered. That is the ladder's doing,
not the stop's.

Shipped off by default.

THE SAME RULES ON 1h, 4h AND 1d
--------------------------------
The channel is fitted on the base frame, so changing the base changes
everything. Run with --timeframe: the config's "timeframe" key overrides
the class attribute and will silently keep you on 1h otherwise.

Two things in the parent assume an intraday base and break on 1d. The
@informative("4h") is lower than the base and freqtrade refuses it -
shadow populate_indicators_4h WITHOUT the decorator to deregister it. And
a daily candle is stamped 00:00 UTC, so the parent's "Monday from 10:00
local" entry window never matches and the strategy makes no trades at
all; buy_hour_local has to drop to 0.

    BTC/USDT 2019-2026, 12,000 wallet, one buy of the whole wallet plus
    the confirmed-break stop:

    base   stops   deployed    value   vs DCA   vs its no-sell twin
    1h       199  2,387,486   44,130   +25.5%        -78.2%
    4h        57    696,682  103,475  +194.3%        -48.7%
    1d         1     24,024  240,022  +582.7%        +23.6%

    the same, over eight one-year windows, 2,000 wallet:

    window     BTC move       1h       4h       1d   plain DCA
    2019          +94%     3,834    5,378    3,699       2,193
    2020         +303%     5,201    5,932    6,217       4,625
    2021          +59%     1,166    3,536    2,990       2,027
    2022          -65%       619      699      854       1,542
    2023         +156%     3,749    4,375    5,064       2,728
    2024         +120%     3,715    3,762    4,158       2,677
    2025           -7%     1,516    1,894    1,810       1,828
    last 12m      -46%     1,080    1,488    1,164       1,676
    sum                   20,880   27,064   25,956      19,296
                           +8.2%   +40.3%   +34.5%           -

4h IS THE REAL IMPROVEMENT; 1d IS BUY-AND-HOLD WEARING A STOP
--------------------------------------------------------------
Going from 1h to 4h cuts the stops from 199 to 57 and more than doubles
the result, exactly as the whipsaw explanation predicts: a 1h channel
with a 5% median width and a 3-day median span breaks constantly in a
choppy market, and each break is a round trip paying fees into noise.
2021 shows it cleanest - 40 stops on 1h against 4, and 1,166 against
3,536.

The daily column looks better still on the full cycle and it is not a
better strategy. The stop fires ZERO times in seven of the eight windows
and once in the eighth; over the whole cycle it fires once. Cr1dStop is
not a stop-loss strategy, it is "buy the whole wallet at the first daily
lower rail and hold", and its 240,022 is a lump sum bought at a good
moment in January 2019 - the lump-sum reference on the same data is
203,740. Its +23.6% over its own twin rests on 34 exits, of which one is
the stop and the rest are the parent's take-profit, on a sample of a
single path.

So the ordering across timeframes is the same monotone result this
project keeps producing, in a new guise: the less the strategy does, the
better it does. 1h trades hardest and finishes worst, 4h trades less and
finishes better, 1d barely trades and finishes best, and the thing that
beats all three is holding what you bought. Against its own no-sell twin
the stop is -78.2% on 1h and -48.7% on 4h; the timeframe only decides how
much it costs.

And all three still lose 2022 badly - -44.6% to -59.9% against plain DCA
in the year a stop is supposed to earn its keep.

The range variant (no ladder, no stop) moves the other way and stays
flat throughout: -6.9% on 1h, -5.0% on 4h, -10.1% on 1d against plain
DCA. Nothing there depends on the timeframe either.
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
    # SIZING FROM THE WALLET INSTEAD OF THE RESERVE
    # ------------------------------------------------------------------
    # The reserve only ever holds what the weekly contribution has put
    # into it, so early buys are tiny and most of the wallet sits idle for
    # years. Set this above zero to size every buy off the wallet instead;
    # 0.0 keeps the reserve behaviour the measured numbers were taken on.
    #
    # Every buy is then the SAME fraction, rail buys and averaging-down
    # alike - cr_buy_ratio and the cr_rebuy_ratio_* are not consulted.
    cr_wallet_ratio = DecimalParameter(
        0.00, 0.50, default=0.00, decimals=2, space="buy", optimize=True
    )
    # False: a fraction of the cash still free, so it decays and never
    # runs out. True: a fraction of the STARTING wallet, a fixed amount
    # that empties the account after a handful of buys.
    cr_wallet_fixed = BooleanParameter(default=False, space="buy", optimize=True)

    # ------------------------------------------------------------------
    # THE THREE-TRANCHE LADDER
    # ------------------------------------------------------------------
    # Split the wallet into three equal buys and never make a fourth.
    # The first is the working tranche; the other two are held back for
    # the case the position goes badly underwater and the entry needs
    # averaging down. This overrides every other sizing rule when on.
    cr_ladder_enable = BooleanParameter(default=False, space="buy", optimize=True)
    cr_ladder_tranche = DecimalParameter(
        0.10, 0.50, default=0.33, decimals=2, space="buy", optimize=True
    )
    cr_ladder_max_buys = IntParameter(1, 6, default=3, space="buy", optimize=True)
    # How far underwater before the next tranche is released. Tranche 2
    # needs this much, tranche 3 twice as much - "cena isla velmi dole",
    # not an ordinary dip.
    cr_ladder_drawdown = DecimalParameter(
        0.05, 0.50, default=0.15, decimals=2, space="buy", optimize=True
    )

    # ------------------------------------------------------------------
    # STOP OUT ON A CONFIRMED BREAK OF THE TUNNEL
    # ------------------------------------------------------------------
    # This is the one rule in the file that SELLS AT A LOSS, and it is
    # deliberately exempt from cr_sell_min_profit. A stop that waits for
    # profit is not a stop. The two rules cannot both hold, so turning
    # this on retires "never sell at a loss".
    cr_stop_enable = BooleanParameter(default=False, space="sell", optimize=True)
    cr_stop_fraction = DecimalParameter(
        0.10, 1.00, default=1.00, decimals=2, space="sell", optimize=True
    )
    # After stopping out, let the ladder buy back in at the next lower
    # rail. Without this the strategy is a single one-shot trade and the
    # stop simply ends it.
    cr_stop_reenter = BooleanParameter(default=True, space="sell", optimize=True)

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

        # Basis for the fixed wallet-sizing mode. dry_run_wallet is the
        # starting capital in backtest and dry run; live has no such
        # number, so fall back to whatever is actually on the exchange.
        try:
            self._start_wallet = float(self.config.get("dry_run_wallet") or 0.0)
        except (TypeError, ValueError):
            self._start_wallet = 0.0
        if self._start_wallet <= 0:
            self._start_wallet = self._free_stake()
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
    def _stop_slice(self, trade: Trade, rate: float,
                    min_stake: Optional[float]) -> float:
        """
        The quote value to liquidate on a stop.

        freqtrade cannot close a position from adjust_trade_position, so a
        "full" stop leaves the exchange minimum behind as dust rather than
        being silently rejected for leaving too little.
        """
        return self._exit_stake(
            trade, float(self.cr_stop_fraction.value), rate, min_stake
        )

    def _ladder_stake(self, trade: Trade, profit: float,
                      min_stake: Optional[float], max_stake: float) -> float:
        """
        One rung of the three-tranche ladder, or 0.0 if none is due.

        Rung 1 is the working tranche and fires on the ordinary rail
        signal. Rungs 2 and 3 are the reserve against a bad entry: they
        need the position to be underwater by cr_ladder_drawdown for each
        rung already taken, and nothing else.

        An earlier version also demanded a confirmed break out of the
        channel and a touch of a 4h or 1d support before releasing them.
        That conjunction fired ZERO times in 7.5 years - the ladder spent
        one third of the wallet and sat on the other two thirds for the
        whole backtest. The spec is "price went very low and the entry
        needs averaging", which is a drawdown condition on its own.
        """
        done = self._get_int(trade, "cr_rungs", 0)
        if done >= int(self.cr_ladder_max_buys.value):
            return 0.0
        if done > 0:
            needed = -abs(float(self.cr_ladder_drawdown.value)) * done
            if not (profit <= needed):
                return 0.0

        basis = self._start_wallet
        if not np.isfinite(basis) or basis <= 0:
            return 0.0
        stake = min(basis * float(self.cr_ladder_tranche.value),
                    max_stake, self._free_stake())
        if min_stake is not None and stake < min_stake:
            return 0.0
        return float(stake)

    def _range_tranche(self, reserve: float, ratio: float, dev: float,
                       min_stake: Optional[float], max_stake: float) -> float:
        """
        Size one buy, from the virtual reserve or from the wallet.

        Wallet mode ignores `ratio` on purpose: the point of it is that
        every buy is the same fraction of the wallet.
        """
        w = float(self.cr_wallet_ratio.value)
        if w <= 0:
            return self._tranche(reserve, ratio, dev, min_stake, max_stake)

        if self.cr_wallet_fixed.value:
            basis = self._start_wallet
        else:
            basis = self._free_stake()
        if not np.isfinite(basis) or basis <= 0:
            return 0.0

        stake = min(basis * w * self._discount_multiplier(dev),
                    max_stake, self._free_stake())
        if min_stake is not None and stake < min_stake:
            return 0.0
        return float(stake)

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

        # ---- STOP: the tunnel gave way, get out at whatever it costs ----
        if (self.cr_stop_enable.value
                and bool(last.get("cr_break_conf", 0))
                and self._cooled(trade, "cr_last_stop", current_time, cooldown)):
            stake = self._stop_slice(trade, current_exit_rate, min_stake)
            if stake > 0:
                self._stamp(trade, "cr_last_stop", current_time)
                logger.info(
                    "%s: confirmed break out of the tunnel at %.1f%% - "
                    "stopping out %.2f %s.",
                    trade.pair, current_exit_profit * 100, stake,
                    self._quote_currency,
                )
                return -stake, f"cr_stop_{self._week_id(current_time)}"

        # ---- SELL at the upper rail, never at a loss ----
        if (bool(last.get("cr_at_high_conf", 0))
                and current_exit_profit >= float(self.cr_sell_min_profit.value)
                and self._cooled(trade, "cr_last_sell", current_time, cooldown)):
            rate = float(current_exit_rate or 0.0)
            frac = float(self.cr_sell_fraction.value)
            stake = self._exit_stake(trade, frac, rate, min_stake)
            if stake > 0:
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
                if self.cr_ladder_enable.value:
                    stake = self._ladder_stake(
                        trade, current_exit_profit, min_stake, max_stake
                    )
                else:
                    stake = self._range_tranche(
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
            if self.cr_ladder_enable.value:
                stake = self._ladder_stake(
                    trade, current_exit_profit, min_stake, max_stake
                )
            else:
                stake = self._range_tranche(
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
            if self.cr_ladder_enable.value:
                rungs = self._get_int(trade, "cr_rungs", 0) + 1
                self._set_if_changed(trade, "cr_rungs", rungs)
                logger.info(
                    "%s: ladder rung %d of %d filled.", pair, rungs,
                    int(self.cr_ladder_max_buys.value),
                )
            self._store_cash(
                trade,
                reserve=max(
                    0.0,
                    self._get_reserve(trade) - self._spent_quote(trade, order),
                ),
            )
            return
        if order.ft_order_side == trade.exit_side and tag.startswith("cr_stop_"):
            try:
                fee = float(trade.fee_close or 0.0)
            except (TypeError, ValueError):
                fee = 0.0
            net = max(0.0, self._filled_quote_value(order) * (1 - max(0.0, fee)))
            # A stop is capital preservation: everything back to the
            # reserve, and the ladder is rearmed so the next lower rail
            # can put it to work again.
            self._store_cash(trade, reserve=self._get_reserve(trade) + net)
            if self.cr_stop_reenter.value:
                self._set_if_changed(trade, "cr_rungs", 0)
                self._set_if_changed(trade, "cr_break_at", 0)
                logger.info("%s: stopped out, ladder rearmed.", pair)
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
