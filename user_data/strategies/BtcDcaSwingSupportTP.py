# -*- coding: utf-8 -*-
"""
BtcDcaSwingSupportTP
====================

Freqtrade spot accumulation strategy for BTC against a fiat/stable quote
(BTC/EURC, BTC/EUR, BTC/USDT, ...).

All amounts below are in the STAKE (quote) currency of the configured pair
and default to the EUR-sized plan. Re-scale them per config file with a
"btc_dca" block - see `scripts/new-config.py`.

Core logic
----------
- Budget target: ~100/month (23/week).
  * from Monday 10:00 Europe/Vienna onward (with catch-up if the slot is
    missed for any reason):
      - normal/stress: 15 base BTC buy
      - pump: 5 base BTC buy
      - whatever is NOT spent out of the 23 weekly budget goes to the
        virtual cash reserve, so a weekly contribution can never evaporate
- Support accumulation:
  * S1 = latest confirmed daily swing low
  * S2 = latest confirmed weekly swing low
  * a support is "hit" when the candle WICKS into it and still HOLDS
    (the close does not settle decisively below it)
  * tranche size scales with the discount vs. the 200D SMA: the cheaper
    BTC is, the bigger the reserve tranche that gets deployed
  * the stress/capitulation regime does not reduce buying, it only
    requires a 1h stabilisation before the reserve is deployed
  * if the reserve is not deployed for `reserve_idle_weeks`, a fallback
    tranche is deployed anyway so cash does not sit idle forever
- Pump protection:
  * reduce the base buy from 15 to 5 and pause support buys while BTC is
    strongly overextended above the 200D SMA
- Profit realization:
  * soft TP from +30% trade profit when BTC is overextended: sell 10% of
    the POSITION
  * hard TP from +50% trade profit in stronger mania: sell 15%
  * maximum 35% of the position sold in one overheat cycle
  * TP proceeds are split: `tp_profit_bank_ratio` goes to a profit bank
    that is never redeployed, the rest goes back to the buy reserve
  * the TP cycle only resets after BTC has cooled toward the 200D SMA for
    `tp_cycle_reset_days` consecutive days

IMPORTANT
---------
- Designed for Binance SPOT, ONE pair, ONE trade per bot.
- Use dry_run first.
- This is an accumulation/risk-management system, not a claim of
  guaranteed returns.
- Freqtrade times are handled as UTC internally; Monday 10:00 is converted
  to Europe/Vienna, including daylight-saving time.
- All decision signals are evaluated on the last CLOSED candle (`_conf`
  columns) so live and backtest behave identically (no repainting on the
  in-progress candle).
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
from pandas import DataFrame, Series
from zoneinfo import ZoneInfo

from freqtrade.persistence import Order, Trade
from freqtrade.strategy import (
    BooleanParameter,
    DecimalParameter,
    IntParameter,
    IStrategy,
    informative,
)

logger = logging.getLogger(__name__)


class BtcDcaSwingSupportTP(IStrategy):
    INTERFACE_VERSION = 3
    can_short = False

    # ------------------------------------------------------------------
    # BASE FREQTRADE SETTINGS
    # ------------------------------------------------------------------
    timeframe = "1h"
    process_only_new_candles = True

    # startup_candle_count is expressed in the BASE timeframe (1h).
    # The slowest indicator is SMA200 on the 1d informative:
    #   200 days * 24h = 4800 candles, plus the 1w pivots/RSI
    #   (~20 weeks = 3360 candles).
    # 4999 h = ~208 days, so SMA200 is already valid on the first
    # tradeable candle. This is also the hard ceiling Freqtrade allows:
    # anything above 5x the exchange candle limit (5 * 1000 for Binance
    # 1h) is rejected outright with a configuration error.
    # The original value of 250 (= ~10 days) left sma200_1d as NaN for the
    # first ~200 days of every backtest, which silently disabled the pump,
    # TP and reset logic entirely.
    startup_candle_count = 4999

    # Long-term accumulation: no normal exit signal / ROI exit.
    use_exit_signal = False
    minimal_roi = {"0": 100.0}
    stoploss = -0.99
    trailing_stop = False

    # Enable DCA and partial exits.
    position_adjustment_enable = True
    max_entry_position_adjustment = 10000

    # ------------------------------------------------------------------
    # LOCAL WEEKLY SCHEDULE
    # ------------------------------------------------------------------
    local_tz_name = "Europe/Vienna"
    buy_weekday_local = 0       # Monday
    buy_hour_local = 10         # 10:00 Vienna/Bratislava local time

    # ------------------------------------------------------------------
    # WEEKLY BUDGET
    # ------------------------------------------------------------------
    # All amounts are denominated in the STAKE (quote) currency of the pair
    # - EURC, EUR, USDT, ... - so they have to be re-scaled whenever the
    # quote currency changes. Override them per config file with:
    #
    #   "btc_dca": {
    #       "base_buy": 17.0, "base_buy_pump": 6.0, "reserve_add": 9.0
    #   }
    #
    # Default: 15 + 8 = 23 per week -> ~99.7 per average month (52/12).
    base_buy_normal = 15.0
    base_buy_pump = 5.0
    reserve_add = 8.0

    @property
    def weekly_budget(self) -> float:
        """Total weekly cash contribution (spent + reserved)."""
        return float(self.base_buy_normal) + float(self.reserve_add)

    # ------------------------------------------------------------------
    # SWING LOW / SUPPORT SETTINGS
    # ------------------------------------------------------------------
    # Structural, deliberately not hyperopted.
    pivot_left = 2
    pivot_right = 2

    # How deep into the support the wick may go and still count as a hit.
    daily_offset = DecimalParameter(
        0.0005, 0.0200, default=0.003, decimals=4, space="buy", optimize=True
    )
    weekly_offset = DecimalParameter(
        0.0010, 0.0300, default=0.005, decimals=4, space="buy", optimize=True
    )

    # A support only counts as HELD if the close does not settle more than
    # this far below it.
    support_hold_buffer = DecimalParameter(
        0.0000, 0.0300, default=0.010, decimals=4, space="buy", optimize=True
    )

    # Reserve sizing (fraction of the reserve deployed per tranche).
    s1_ratio = DecimalParameter(
        0.05, 0.60, default=0.30, decimals=2, space="buy", optimize=True
    )
    s2_ratio = DecimalParameter(
        0.20, 1.00, default=0.70, decimals=2, space="buy", optimize=True
    )

    # Discount ladder: the further BTC trades BELOW the 200D SMA, the
    # larger the tranche. multiplier = 1 + (-dev) * scale, capped.
    discount_scale = DecimalParameter(
        0.0, 4.0, default=1.5, decimals=1, space="buy", optimize=True
    )
    discount_mult_max = DecimalParameter(
        1.0, 3.0, default=2.0, decimals=1, space="buy", optimize=True
    )

    # Fallback: do not let the reserve sit idle forever.
    reserve_idle_weeks = IntParameter(
        2, 26, default=8, space="buy", optimize=True
    )
    reserve_idle_ratio = DecimalParameter(
        0.05, 0.50, default=0.20, decimals=2, space="buy", optimize=True
    )

    # ------------------------------------------------------------------
    # PUMP REGIME (persistent state, evaluated on daily data)
    # ------------------------------------------------------------------
    pump_dev_above_sma200 = DecimalParameter(
        0.10, 0.60, default=0.25, decimals=2, space="buy", optimize=True
    )
    pump_rsi_1d = DecimalParameter(
        60.0, 85.0, default=72.0, decimals=1, space="buy", optimize=True
    )
    pump_pct_change_1d = DecimalParameter(
        0.02, 0.15, default=0.06, decimals=3, space="buy", optimize=True
    )
    pump_pct_change_7d = DecimalParameter(
        0.05, 0.50, default=0.20, decimals=2, space="buy", optimize=True
    )

    # ------------------------------------------------------------------
    # STRESS / CAPITULATION REGIME (persistent state, daily data)
    # ------------------------------------------------------------------
    dump_pct_change_1d = DecimalParameter(
        0.04, 0.20, default=0.10, decimals=2, space="buy", optimize=True
    )
    dump_pct_change_7d = DecimalParameter(
        0.08, 0.40, default=0.18, decimals=2, space="buy", optimize=True
    )
    dump_drawdown_30d = DecimalParameter(
        0.10, 0.50, default=0.20, decimals=2, space="buy", optimize=True
    )

    # ------------------------------------------------------------------
    # SOFT TAKE PROFIT
    # ------------------------------------------------------------------
    tp_soft_enable = True
    tp_soft_fraction = DecimalParameter(
        0.02, 0.25, default=0.10, decimals=2, space="sell", optimize=True
    )
    tp_soft_min_profit = DecimalParameter(
        0.10, 1.00, default=0.30, decimals=2, space="sell", optimize=True
    )
    tp_soft_dev_above_sma200 = DecimalParameter(
        0.10, 0.50, default=0.20, decimals=2, space="sell", optimize=True
    )
    tp_soft_rsi_1d = DecimalParameter(
        60.0, 85.0, default=70.0, decimals=1, space="sell", optimize=True
    )
    tp_soft_rsi_1w = DecimalParameter(
        50.0, 80.0, default=60.0, decimals=1, space="sell", optimize=True
    )

    # ------------------------------------------------------------------
    # HARD / MANIA TAKE PROFIT
    # ------------------------------------------------------------------
    tp_hard_enable = True
    tp_hard_fraction = DecimalParameter(
        0.05, 0.35, default=0.15, decimals=2, space="sell", optimize=True
    )
    tp_hard_min_profit = DecimalParameter(
        0.25, 2.00, default=0.50, decimals=2, space="sell", optimize=True
    )
    tp_hard_dev_above_sma200 = DecimalParameter(
        0.25, 0.90, default=0.40, decimals=2, space="sell", optimize=True
    )
    tp_hard_rsi_1d = DecimalParameter(
        65.0, 90.0, default=78.0, decimals=1, space="sell", optimize=True
    )
    tp_hard_rsi_1w = DecimalParameter(
        55.0, 85.0, default=70.0, decimals=1, space="sell", optimize=True
    )

    # Never sell more than this fraction of the position per overheat cycle.
    tp_max_cycle_fraction = DecimalParameter(
        0.10, 0.60, default=0.35, decimals=2, space="sell", optimize=True
    )

    # A new TP cycle only starts after the market has cooled BELOW
    # sma200 * (1 + tp_cycle_reset_dev) for N consecutive DAYS.
    # The old single-candle reset at +15% above the SMA200 fired during
    # ordinary bull-market corrections and re-armed the 35% cap repeatedly.
    tp_cycle_reset_dev = DecimalParameter(
        -0.10, 0.20, default=0.00, decimals=2, space="sell", optimize=True
    )
    tp_cycle_reset_days = IntParameter(
        3, 60, default=21, space="sell", optimize=True
    )

    # Share of TP proceeds banked and NEVER redeployed into BTC.
    tp_profit_bank_ratio = DecimalParameter(
        0.0, 1.0, default=0.5, decimals=2, space="sell", optimize=True
    )

    # ------------------------------------------------------------------
    # TAKE PROFIT TIMING GATES
    # ------------------------------------------------------------------
    # Every other TP condition is RELATIVE (stretched vs the 200D SMA,
    # RSI, profit on the average cost basis). Early in a cycle those are
    # trivially satisfied at prices that later look like the bottom - the
    # 2019 and 2020 exits fired in the 5th-24th percentile of the whole
    # price history and left 141-400% on the table within 180 days.
    #
    # The gates below add the missing ABSOLUTE / STRUCTURAL context.

    # Only sell when price is near the high of the last N days.
    tp_require_cycle_high = BooleanParameter(
        default=True, space="sell", optimize=True
    )
    tp_cycle_high_ratio = DecimalParameter(
        0.60, 1.00, default=0.90, decimals=2, space="sell", optimize=True
    )
    tp_cycle_high_days = IntParameter(
        120, 1095, default=730, space="sell", optimize=True
    )

    # Do not take profit out of a position that has barely started
    # accumulating - a young DCA position clears +30% far too easily.
    # MEASURED: with the cycle-high gate on, this changes nothing at all
    # (the 2019 exits it would block are already blocked), so it defaults
    # to off. Kept as a hyperopt knob rather than dead code.
    tp_min_position_weeks = IntParameter(
        0, 104, default=0, space="sell", optimize=True
    )

    # Scale the sold fraction with how extreme the extension is: a small
    # slice at the soft threshold, the full fraction deep into mania.
    # MEASURED: this is a preference dial, not an edge. It keeps more BTC
    # (0.180 vs 0.160 on BTC/USDT 2019-2026) at the cost of less cash, so
    # it helps if BTC ends high and hurts if it ends low. Off by default;
    # turn it on if you would rather hold coins than realised cash.
    tp_scale_with_extension = BooleanParameter(
        default=False, space="sell", optimize=True
    )
    tp_scale_full_dev = DecimalParameter(
        0.30, 1.20, default=0.60, decimals=2, space="sell", optimize=True
    )
    tp_scale_min_mult = DecimalParameter(
        0.10, 1.00, default=0.35, decimals=2, space="sell", optimize=True
    )

    # ------------------------------------------------------------------
    # PLOTTING
    # ------------------------------------------------------------------
    plot_config = {
        "main_plot": {
            "sma200_1d_live": {"color": "orange"},
            "pivot_low_1d_live": {"color": "green"},
            "pivot_low_1w_live": {"color": "blue"},
            "ema20_1h": {"color": "grey"},
        },
        "subplots": {
            "RSI": {
                "rsi14_1d_live": {"color": "red"},
                "rsi14_1w_live": {"color": "purple"},
            },
            "Regime": {
                "pump_block_conf": {"color": "red"},
                "stress_block_conf": {"color": "blue"},
                "tp_reset_conf": {"color": "green"},
            },
            "Support": {
                "hit_s1_conf": {"color": "green"},
                "hit_s2_conf": {"color": "blue"},
                "bounce_1h_conf": {"color": "grey"},
            },
        },
    }

    # Columns whose value is read on the last CLOSED candle.
    DECISION_COLUMNS = (
        "hit_s1",
        "hit_s2",
        "bounce_1h",
        "pump_block",
        "stress_block",
        "tp_soft_signal",
        "tp_hard_signal",
        "tp_reset",
        "dev_sma200",
        "near_cycle_high",
    )

    # ------------------------------------------------------------------
    # LIFECYCLE
    # ------------------------------------------------------------------
    def bot_start(self, **kwargs) -> None:
        self._missing_columns: set = set()

        if self.config.get("position_stacking", False):
            raise ValueError(
                "BtcDcaSwingSupportTP requires position_stacking=False - "
                "the whole reserve/TP accounting lives on a single trade."
            )

        max_open = self.config.get("max_open_trades", 1)
        if max_open != 1:
            logger.warning(
                "BtcDcaSwingSupportTP is designed for max_open_trades=1 "
                "(currently %s). Every additional trade keeps its own, "
                "independent cash reserve.",
                max_open,
            )

        whitelist = self.config.get("exchange", {}).get("pair_whitelist", [])
        if len(whitelist) > 1:
            logger.warning(
                "BtcDcaSwingSupportTP is designed for a single pair "
                "(the whitelist currently has %d entries).",
                len(whitelist),
            )

        # Per-config budget, so the same strategy can run against EURC, EUR
        # or USDT without editing the source.
        budget_cfg = self.config.get("btc_dca") or {}
        self.base_buy_normal = float(budget_cfg.get("base_buy", self.base_buy_normal))
        self.base_buy_pump = float(budget_cfg.get("base_buy_pump", self.base_buy_pump))
        self.reserve_add = float(budget_cfg.get("reserve_add", self.reserve_add))

        if self.base_buy_pump > self.base_buy_normal:
            logger.warning(
                "base_buy_pump (%.2f) is larger than base_buy (%.2f) - pump "
                "protection would increase the buy instead of shrinking it.",
                self.base_buy_pump,
                self.base_buy_normal,
            )

        logger.info(
            "%s weekly budget: %.2f %s base buy (%.2f during a pump) "
            "+ %.2f reserve = %.2f %s per week.",
            whitelist[0] if whitelist else "?",
            self.base_buy_normal,
            self._quote_currency,
            self.base_buy_pump,
            self.reserve_add,
            self.weekly_budget,
            self._quote_currency,
        )

    # ------------------------------------------------------------------
    # HELPERS
    # ------------------------------------------------------------------
    @staticmethod
    def _week_id(dt: datetime) -> int:
        iso = dt.isocalendar()
        return int(iso.year * 100 + iso.week)

    def _to_local(self, dt: datetime) -> datetime:
        """Convert a Freqtrade datetime to Europe/Vienna safely."""
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(ZoneInfo(self.local_tz_name))

    @staticmethod
    def _rsi(series: Series, period: int = 14) -> Series:
        """Wilder-style RSI implemented without a TA-Lib dependency."""
        delta = series.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)

        avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()

        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))

        # A window with gains but no losses at all is RSI 100, not
        # "unknown". Without this the zero-division guard above turned a
        # pure melt-up into a neutral 50 and suppressed the pump/TP
        # signals exactly when they matter most.
        rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)

        # Remaining NaNs are the warm-up rows and flat (no gain, no loss)
        # stretches - both are genuinely neutral.
        return rsi.fillna(50.0)

    @staticmethod
    def _pivot_low_confirmed(low_series: Series, left: int, right: int):
        """
        Confirmed swing low without lookahead in the emitted signal.

        A pivot is confirmed only after `right` candles have completed.
        Example with left=2, right=2: the candidate low must be <= the lows
        of the two candles before and after it.
        """
        window = left + right + 1
        candidate = low_series.shift(right)
        rolling_min = low_series.rolling(window).min()
        return np.where(candidate == rolling_min, candidate, np.nan)

    def _series_or_default(
        self, dataframe: DataFrame, column: str, default: float
    ) -> Series:
        """
        Return an informative column, or a constant fallback series.

        A missing column means the informative merge silently changed
        shape/name. That used to make the whole strategy go quiet without
        any warning, so it is now logged loudly (once per column).
        """
        if column in dataframe.columns:
            return dataframe[column]

        missing = getattr(self, "_missing_columns", None)
        if missing is None:
            missing = self._missing_columns = set()
        if column not in missing:
            missing.add(column)
            logger.error(
                "Informative column '%s' is missing - falling back to %s. "
                "Signals depending on it will be inactive!",
                column,
                default,
            )
        return Series(default, index=dataframe.index, dtype="float64")

    @property
    def _quote_currency(self) -> str:
        """Configured stake currency (EURC by default; EUR works the same)."""
        return str(self.config.get("stake_currency", "EURC"))

    def _base_buy_amount(self, pump: bool) -> float:
        return float(self.base_buy_pump if pump else self.base_buy_normal)

    def _free_stake(self) -> float:
        """
        Actually available quote balance (EURC), or +inf when unknown.

        The reserve is virtual: nothing guarantees that the EURC it claims
        to hold has really been deposited. Every stake is therefore capped
        by the real free balance.
        """
        try:
            return float(self.wallets.get_free(self.config["stake_currency"]))
        except Exception:
            return float("inf")

    @staticmethod
    def _filled_quote_value(order: Order) -> float:
        """
        Actual filled quote value (EURC for BTC/EURC), gross of fees.
        Prefer safe_cost, fall back to filled * average/safe_price.
        """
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

    def _net_sell_proceeds(self, trade: Trade, order: Order) -> float:
        """
        Net EURC received from a sell.

        On Binance spot the sell fee is charged in the quote currency, so
        the reserve has to be credited with cost * (1 - fee); otherwise the
        virtual reserve slowly drifts above the real balance.
        """
        gross = self._filled_quote_value(order)
        try:
            fee = float(trade.fee_close or 0.0)
        except Exception:
            fee = 0.0
        return max(0.0, gross * (1.0 - max(0.0, fee)))

    def _exit_stake(self, trade: Trade, fraction: float, rate: float,
                    min_stake: Optional[float]) -> float:
        """
        The quote value to return from adjust_trade_position in order to
        sell `fraction` of the POSITION. 0.0 when it cannot be executed.

        This is not the same as the fraction's market value, and getting
        it wrong is silent. Freqtrade converts a negative stake back into
        coins with

            amount = stake * trade.amount / trade.stake_amount
                                        (backtesting.py, _get_adjust_trade)

        - it divides by the AVERAGE ENTRY rate, not the current one. So
        the stake handed back has to be a fraction of the COST BASIS.
        Sizing it off the current value, `trade.amount * fraction * rate`,
        actually sells

            fraction * (1 + profit)

        of the coins: 9% instead of 6% at a +50% profit, 24% at +300%, and
        above 1/fraction it asks for more than the position holds, which
        freqtrade rejects without an error - the exit simply never
        happens. That was the bug behind 195 of 199 stop-outs silently
        failing to fill.
        """
        try:
            amount = float(trade.amount)
            basis = float(trade.stake_amount)
        except (TypeError, ValueError):
            return 0.0
        frac = min(max(float(fraction), 0.0), 1.0)
        if amount <= 0 or basis <= 0 or not rate or rate <= 0 or frac <= 0:
            return 0.0

        # Freqtrade refuses an exit that would leave dust behind, so trim
        # the fraction until the remainder clears the exchange minimum
        # with a little room for rounding.
        if min_stake is not None:
            keep = min_stake * 1.02
            if amount * (1 - frac) * rate < keep:
                frac = 1.0 - keep / (amount * rate)
            if frac <= 0:
                return 0.0
            if basis * frac < min_stake:
                return 0.0
        return float(basis * frac)

    def _spent_quote(self, trade: Trade, order: Order) -> float:
        """
        EURC actually spent on a buy.

        On Binance spot the buy fee is charged in the base currency (you
        simply receive slightly less BTC), so the EURC outflow equals cost.
        """
        return max(0.0, self._filled_quote_value(order))

    # ------------------------------------------------------------------
    # TRADE STATE (custom data + crash-safe JSON mirror)
    # ------------------------------------------------------------------
    def _mirror_path(self) -> Optional[Path]:
        """Path of the reserve mirror file (live & dry-run only)."""
        try:
            if self.dp is None or self.dp.runmode.value not in ("live", "dry_run"):
                return None
        except Exception:
            return None

        base = self.config.get("user_data_dir")
        if not base:
            return None

        # One file per bot: running BTC/EURC and BTC/USDT side by side must
        # not turn a shared mirror into a read-modify-write race.
        bot_name = str(self.config.get("bot_name") or "default")
        slug = re.sub(r"[^A-Za-z0-9_.-]", "_", bot_name)
        return Path(base) / f"btc_dca_swing_state_{slug}.json"

    def _mirror_load(self) -> dict:
        path = self._mirror_path()
        if path is None or not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning("Could not read the reserve mirror %s: %s", path, exc)
            return {}

    def _mirror_save(self, pair: str, reserve: float, profit_bank: float) -> None:
        path = self._mirror_path()
        if path is None:
            return

        data = self._mirror_load()
        data[pair] = {
            "reserve_eur": float(reserve),
            "profit_bank_eur": float(profit_bank),
            "updated": datetime.now(timezone.utc).isoformat(),
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(path)
        except Exception as exc:
            logger.warning("Could not write the reserve mirror %s: %s", path, exc)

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
        """Avoid a DB write on every single bot iteration."""
        current = trade.get_custom_data(key=key, default=None)
        if current == value:
            return
        trade.set_custom_data(key=key, value=value)

    def _get_reserve(self, trade: Trade) -> float:
        return self._get_float(trade, "reserve_eur", 0.0)

    def _get_bank(self, trade: Trade) -> float:
        return self._get_float(trade, "profit_bank_eur", 0.0)

    def _store_cash(
        self,
        trade: Trade,
        reserve: Optional[float] = None,
        profit_bank: Optional[float] = None,
    ) -> None:
        if reserve is None:
            reserve = self._get_reserve(trade)
        if profit_bank is None:
            profit_bank = self._get_bank(trade)

        reserve = max(0.0, float(reserve))
        profit_bank = max(0.0, float(profit_bank))

        self._set_if_changed(trade, "reserve_eur", reserve)
        self._set_if_changed(trade, "profit_bank_eur", profit_bank)
        self._mirror_save(trade.pair, reserve, profit_bank)

    # ------------------------------------------------------------------
    # INFORMATIVE TIMEFRAMES
    # ------------------------------------------------------------------
    @informative("1d")
    def populate_indicators_1d(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["pivot_low"] = self._pivot_low_confirmed(
            dataframe["low"],
            self.pivot_left,
            self.pivot_right,
        )
        dataframe["pivot_low_ffill"] = dataframe["pivot_low"].ffill()

        dataframe["sma200"] = dataframe["close"].rolling(200).mean()
        dataframe["rsi14"] = self._rsi(dataframe["close"], 14)
        dataframe["pct_change"] = dataframe["close"].pct_change()
        dataframe["pct_change_7"] = dataframe["close"].pct_change(7)

        dataframe["dev_sma200"] = (dataframe["close"] / dataframe["sma200"]) - 1.0
        dataframe["drawdown_30"] = (
            dataframe["close"] / dataframe["close"].rolling(30).max()
        ) - 1.0

        # --------------------------------------------------------------
        # PUMP REGIME
        # Persistent state: "stretched above the 200D SMA" AND at least one
        # sign of overheating. The old version additionally required a
        # >+6% day, which turned the regime into a one-candle event that
        # virtually never fired.
        # --------------------------------------------------------------
        stretched = (dataframe["sma200"] > 0) & (
            dataframe["dev_sma200"] > self.pump_dev_above_sma200.value
        )
        overheated = (
            (dataframe["rsi14"] > self.pump_rsi_1d.value)
            | (dataframe["pct_change"] > self.pump_pct_change_1d.value)
            | (dataframe["pct_change_7"] > self.pump_pct_change_7d.value)
        )
        dataframe["pump_regime"] = (stretched & overheated).astype("int")

        # --------------------------------------------------------------
        # STRESS / CAPITULATION REGIME
        # A persistent state instead of a single "-10% day AND RSI<30"
        # candle. Stress does NOT reduce buying, it only asks for
        # stabilisation first.
        # --------------------------------------------------------------
        dataframe["stress_regime"] = (
            (dataframe["pct_change"] < -self.dump_pct_change_1d.value)
            | (dataframe["pct_change_7"] < -self.dump_pct_change_7d.value)
            | (dataframe["drawdown_30"] < -self.dump_drawdown_30d.value)
        ).astype("int")

        # --------------------------------------------------------------
        # TP CYCLE RESET
        # Requires a SUSTAINED cool-down, otherwise a normal bull-market
        # correction re-arms the "max 35% per cycle" cap over and over.
        # --------------------------------------------------------------
        cooled = (
            (dataframe["sma200"] > 0)
            & (dataframe["dev_sma200"] < self.tp_cycle_reset_dev.value)
        ).astype("int")
        window = max(1, int(self.tp_cycle_reset_days.value))
        dataframe["tp_cooled"] = (
            cooled.rolling(window).min().fillna(0) >= 1
        ).astype("int")

        # --------------------------------------------------------------
        # CYCLE HIGH
        # Freqtrade widens the 1d informative by startup_candle_count DAYS
        # (~13.7 years), so this rolling window sees the full downloaded
        # history, not just the backtest timerange.
        # --------------------------------------------------------------
        high_window = max(1, int(self.tp_cycle_high_days.value))
        dataframe["cycle_high"] = (
            dataframe["close"].rolling(high_window, min_periods=30).max()
        )
        dataframe["near_cycle_high"] = (
            dataframe["close"]
            >= dataframe["cycle_high"] * self.tp_cycle_high_ratio.value
        ).astype("int")

        # Weekly swing low + weekly RSI, derived from this same daily frame.
        dataframe = self._weekly_from_daily(dataframe)

        return dataframe

    def _weekly_from_daily(self, dataframe: DataFrame) -> DataFrame:
        """
        Weekly swing low + weekly RSI, resampled from the daily frame.

        A separate @informative("1w") is not usable here: Freqtrade widens
        the loaded range by `startup_candle_count` candles OF THE
        INFORMATIVE TIMEFRAME, so 4999 weeks reaches back to 1923 and
        `datetime.fromtimestamp()` raises OSError on Windows. Capping the
        startup low enough for that would starve the 200-day SMA.

        Resampling is also strictly better than the informative merge: the
        merge shifted weekly values by a full extra week, so the weekly RSI
        used for take profit could be up to two weeks stale.

        No lookahead: the weekly series is shifted by one bar, so any given
        day only ever sees fully COMPLETED weeks.
        """
        weekly = (
            dataframe.set_index("date")
            .resample("W-MON", label="left", closed="left")
            .agg(
                {
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "sum",
                }
            )
            .dropna(subset=["close"])
        )

        weekly["pivot_low"] = self._pivot_low_confirmed(
            weekly["low"], self.pivot_left, self.pivot_right
        )
        weekly["pivot_low_ffill"] = weekly["pivot_low"].ffill()
        weekly["rsi14"] = self._rsi(weekly["close"], 14)

        # Completed weeks only.
        confirmed = weekly[["pivot_low_ffill", "rsi14"]].shift(1)

        mapped = confirmed.reindex(dataframe["date"].to_numpy(), method="ffill")
        dataframe["pivot_low_w"] = mapped["pivot_low_ffill"].to_numpy()
        dataframe["rsi14_w"] = mapped["rsi14"].to_numpy()

        return dataframe

    # ------------------------------------------------------------------
    # MAIN INDICATORS
    # ------------------------------------------------------------------
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Informative columns are automatically suffixed by Freqtrade.
        dataframe["pivot_low_1d_live"] = self._series_or_default(
            dataframe, "pivot_low_ffill_1d", np.nan
        ).ffill()

        dataframe["pivot_low_1w_live"] = self._series_or_default(
            dataframe, "pivot_low_w_1d", np.nan
        ).ffill()

        dataframe["sma200_1d_live"] = self._series_or_default(
            dataframe, "sma200_1d", np.nan
        ).ffill()

        dataframe["rsi14_1d_live"] = self._series_or_default(
            dataframe, "rsi14_1d", 50.0
        ).ffill()

        dataframe["rsi14_1w_live"] = self._series_or_default(
            dataframe, "rsi14_w_1d", 50.0
        ).ffill().fillna(50.0)

        dataframe["pump_regime_live"] = (
            self._series_or_default(dataframe, "pump_regime_1d", 0.0)
            .ffill()
            .fillna(0.0)
        )

        dataframe["stress_regime_live"] = (
            self._series_or_default(dataframe, "stress_regime_1d", 0.0)
            .ffill()
            .fillna(0.0)
        )

        dataframe["tp_cooled_live"] = (
            self._series_or_default(dataframe, "tp_cooled_1d", 0.0)
            .ffill()
            .fillna(0.0)
        )

        # Deviation from the 200D SMA, measured on the responsive 1h close.
        sma200 = dataframe["sma200_1d_live"]
        dataframe["dev_sma200"] = np.where(
            sma200 > 0,
            (dataframe["close"] / sma200) - 1.0,
            np.nan,
        )

        # --------------------------------------------------------------
        # SUPPORT HITS
        # A support is hit when price WICKS into it (low) and still HOLDS
        # (close not decisively below it). The previous version compared
        # the CLOSE against the pivot low, which is the definition of a
        # BROKEN support and was therefore true almost permanently during
        # any downtrend.
        # --------------------------------------------------------------
        s1 = dataframe["pivot_low_1d_live"]
        s2 = dataframe["pivot_low_1w_live"]
        hold = 1.0 - self.support_hold_buffer.value

        dataframe["hit_s1"] = (
            (s1 > 0)
            & (dataframe["low"] <= s1 * (1.0 + self.daily_offset.value))
            & (dataframe["close"] >= s1 * hold)
        ).astype("int")

        dataframe["hit_s2"] = (
            (s2 > 0)
            & (dataframe["low"] <= s2 * (1.0 + self.weekly_offset.value))
            & (dataframe["close"] >= s2 * hold)
        ).astype("int")

        # A decisive break of the weekly support. Informational only - it
        # is no longer a blocker, because refusing to buy when BTC gets
        # cheaper is backwards for an accumulation strategy.
        dataframe["s2_broken"] = (
            (s2 > 0) & (dataframe["close"] < s2 * hold)
        ).astype("int")

        # --------------------------------------------------------------
        # 1h STABILISATION
        # Two consecutive higher closes on a green candle, or a reclaim of
        # the 1h EMA20. The old "green candle OR higher close" was true on
        # roughly two thirds of all candles and filtered nothing.
        # --------------------------------------------------------------
        ema20 = dataframe["close"].ewm(span=20, adjust=False).mean()
        dataframe["ema20_1h"] = ema20

        higher_closes = (dataframe["close"] > dataframe["close"].shift(1)) & (
            dataframe["close"].shift(1) > dataframe["close"].shift(2)
        )
        reclaim = (dataframe["close"] > ema20) & (
            dataframe["close"].shift(1) <= ema20.shift(1)
        )

        dataframe["bounce_1h"] = (
            (dataframe["close"] > dataframe["open"]) & (higher_closes | reclaim)
        ).astype("int")

        # --------------------------------------------------------------
        # REGIMES (from the daily state machine)
        # --------------------------------------------------------------
        dataframe["pump_block"] = (dataframe["pump_regime_live"] > 0).astype("int")
        dataframe["stress_block"] = (dataframe["stress_regime_live"] > 0).astype("int")

        # --------------------------------------------------------------
        # TAKE PROFIT SIGNALS
        # --------------------------------------------------------------
        dataframe["tp_soft_signal"] = (
            (sma200 > 0)
            & (
                dataframe["close"]
                > sma200 * (1.0 + self.tp_soft_dev_above_sma200.value)
            )
            & (dataframe["rsi14_1d_live"] > self.tp_soft_rsi_1d.value)
            & (dataframe["rsi14_1w_live"] > self.tp_soft_rsi_1w.value)
        ).astype("int")

        dataframe["tp_hard_signal"] = (
            (sma200 > 0)
            & (
                dataframe["close"]
                > sma200 * (1.0 + self.tp_hard_dev_above_sma200.value)
            )
            & (dataframe["rsi14_1d_live"] > self.tp_hard_rsi_1d.value)
            & (dataframe["rsi14_1w_live"] > self.tp_hard_rsi_1w.value)
        ).astype("int")

        dataframe["tp_reset"] = (dataframe["tp_cooled_live"] > 0).astype("int")

        dataframe["near_cycle_high"] = (
            self._series_or_default(dataframe, "near_cycle_high_1d", 1.0)
            .ffill()
            .fillna(1.0)
            > 0
        ).astype("int")

        # --------------------------------------------------------------
        # LOCAL CLOCK
        # --------------------------------------------------------------
        dt = dataframe["date"]

        if dt.dt.tz is None:
            dt = dt.dt.tz_localize("UTC")

        dt_local = dt.dt.tz_convert(self.local_tz_name)

        dataframe["weekday_local"] = dt_local.dt.weekday
        dataframe["hour_local"] = dt_local.dt.hour

        # --------------------------------------------------------------
        # CONFIRMED (NON-REPAINTING) DECISION COLUMNS
        # In live trading `get_analyzed_dataframe().iloc[-1]` is the
        # currently FORMING candle, so raw signals flip back and forth
        # within the hour and live diverges from backtest. Every decision
        # is therefore taken on the previous, fully closed candle.
        # --------------------------------------------------------------
        for col in self.DECISION_COLUMNS:
            dataframe[f"{col}_conf"] = dataframe[col].shift(1)

        return dataframe

    # ------------------------------------------------------------------
    # INITIAL ENTRY
    # ------------------------------------------------------------------
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["enter_long"] = 0
        dataframe["enter_tag"] = ""

        # The whole Monday from 10:00 local is a valid entry window, so a
        # single missed or expired candle does not postpone the very first
        # buy by a full week.
        monday_slot = (
            (dataframe["weekday_local"] == self.buy_weekday_local)
            & (dataframe["hour_local"] >= self.buy_hour_local)
            & (dataframe["volume"] > 0)
        )

        dataframe.loc[monday_slot, "enter_long"] = 1
        dataframe.loc[monday_slot, "enter_tag"] = "initial_monday"

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Never perform a full normal strategy exit.
        dataframe["exit_long"] = 0
        return dataframe

    # ------------------------------------------------------------------
    # INITIAL STAKE SIZE
    # ------------------------------------------------------------------
    def custom_stake_amount(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_stake: float,
        min_stake: Optional[float],
        max_stake: float,
        leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs,
    ) -> float:

        if entry_tag != "initial_monday":
            return proposed_stake

        dataframe, _ = self.dp.get_analyzed_dataframe(
            pair=pair,
            timeframe=self.timeframe,
        )

        pump = False
        if dataframe is not None and not dataframe.empty:
            last = dataframe.iloc[-1].squeeze()
            pump = bool(last.get("pump_block_conf", 0))

        stake = min(self._base_buy_amount(pump), max_stake, self._free_stake())

        if min_stake is not None and stake < min_stake:
            logger.info(
                "%s: initial stake %.2f is below min_stake %.2f - skipping entry.",
                pair,
                stake,
                min_stake,
            )
            return 0.0

        return float(stake)

    # ------------------------------------------------------------------
    # RESERVE DEPLOYMENT HELPERS
    # ------------------------------------------------------------------
    def _discount_multiplier(self, dev_sma200: float) -> float:
        """
        Buy MORE the cheaper BTC is relative to its 200D SMA.

        dev >= 0                      -> 1.0 (no bonus)
        dev = -30%, scale = 1.5       -> 1.45, capped by discount_mult_max
        """
        if not np.isfinite(dev_sma200) or dev_sma200 >= 0:
            return 1.0
        mult = 1.0 + (-dev_sma200) * float(self.discount_scale.value)
        return float(min(mult, float(self.discount_mult_max.value)))

    def _tranche(
        self,
        reserve: float,
        ratio: float,
        dev_sma200: float,
        min_stake: Optional[float],
        max_stake: float,
    ) -> float:
        """
        Size one reserve tranche. Returns 0.0 when it cannot be executed.

        Also solves the geometric-decay problem: if the computed tranche is
        below the exchange minimum but the reserve itself is not, the whole
        remaining reserve is deployed instead of being stuck forever.
        """
        if reserve <= 0:
            return 0.0

        desired = reserve * float(ratio) * self._discount_multiplier(dev_sma200)
        stake = min(desired, reserve, max_stake, self._free_stake())

        if min_stake is not None and stake < min_stake:
            # Try to deploy the whole reserve in one go instead.
            stake = min(reserve, max_stake, self._free_stake())
            if stake < min_stake:
                return 0.0

        return float(max(0.0, stake))

    # ------------------------------------------------------------------
    # POSITION MANAGEMENT
    # ------------------------------------------------------------------
    def adjust_trade_position(
        self,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        min_stake: Optional[float],
        max_stake: float,
        current_entry_rate: float,
        current_exit_rate: float,
        current_entry_profit: float,
        current_exit_profit: float,
        **kwargs,
    ):
        # Do not place another adjustment while an order is open. This also
        # prevents duplicate orders while a signal stays true.
        if trade.has_open_orders:
            return None

        dataframe, _ = self.dp.get_analyzed_dataframe(
            pair=trade.pair,
            timeframe=self.timeframe,
        )

        if dataframe is None or dataframe.empty:
            return None

        last = dataframe.iloc[-1].squeeze()

        week_id = self._week_id(current_time)

        pump = bool(last.get("pump_block_conf", 0))
        stress = bool(last.get("stress_block_conf", 0))

        hit_s1 = bool(last.get("hit_s1_conf", 0))
        hit_s2 = bool(last.get("hit_s2_conf", 0))
        bounce_1h = bool(last.get("bounce_1h_conf", 0))

        tp_soft_signal = bool(last.get("tp_soft_signal_conf", 0))
        tp_hard_signal = bool(last.get("tp_hard_signal_conf", 0))
        tp_reset = bool(last.get("tp_reset_conf", 0))
        near_cycle_high = bool(last.get("near_cycle_high_conf", 0))

        try:
            dev_sma200 = float(last.get("dev_sma200_conf", np.nan))
        except Exception:
            dev_sma200 = float("nan")

        # --------------------------------------------------------------
        # RESET THE TP CYCLE AFTER A SUSTAINED COOL-DOWN
        # (only written when it actually changes - this used to hit the DB
        # on every single bot iteration)
        # --------------------------------------------------------------
        sold_cycle = self._get_float(trade, "tp_cycle_sold", 0.0)
        if tp_reset and sold_cycle > 0.0:
            logger.info("%s: TP cycle reset after cool-down.", trade.pair)
            self._set_if_changed(trade, "tp_cycle_sold", 0.0)
            sold_cycle = 0.0

        # --------------------------------------------------------------
        # WEEKLY BUDGET - WITH CATCH-UP
        # Handled BEFORE take profit so that a TP, a busy hour or a bot
        # restart can never swallow a whole week's contribution.
        # --------------------------------------------------------------
        budget_order = self._weekly_budget(
            trade=trade,
            current_time=current_time,
            week_id=week_id,
            pump=pump,
            min_stake=min_stake,
            max_stake=max_stake,
        )
        if budget_order is not None:
            return budget_order

        reserve = self._get_reserve(trade)

        # --------------------------------------------------------------
        # TAKE PROFIT (hard has priority)
        # --------------------------------------------------------------
        tp_order = self._take_profit(
            trade=trade,
            week_id=week_id,
            tp_soft_signal=tp_soft_signal,
            tp_hard_signal=tp_hard_signal,
            sold_cycle=sold_cycle,
            current_exit_rate=current_exit_rate,
            current_exit_profit=current_exit_profit,
            min_stake=min_stake,
            near_cycle_high=near_cycle_high,
            dev_sma200=dev_sma200,
            current_time=current_time,
        )
        if tp_order is not None:
            return tp_order

        # --------------------------------------------------------------
        # PUMP: DO NOT CHASE EXTRA SUPPORT BUYS
        # --------------------------------------------------------------
        if pump:
            return None

        if reserve <= 0:
            return None

        # --------------------------------------------------------------
        # STRESS REGIME
        # Cheap prices are GOOD for accumulation, so stress no longer
        # blocks or shrinks anything - it only requires a 1h stabilisation
        # before the reserve is deployed.
        # --------------------------------------------------------------
        if stress and not bounce_1h:
            return None

        # --------------------------------------------------------------
        # WEEKLY SUPPORT S2 FIRST
        # --------------------------------------------------------------
        last_s2_week = self._get_int(trade, "last_s2_week", 0)

        if hit_s2 and last_s2_week != week_id:
            stake = self._tranche(
                reserve, self.s2_ratio.value, dev_sma200, min_stake, max_stake
            )
            if stake > 0:
                self._set_if_changed(trade, "last_s2_week", week_id)
                self._set_if_changed(trade, "last_deploy_week", week_id)
                return stake, f"dca_s2_{week_id}"

        # --------------------------------------------------------------
        # DAILY SUPPORT S1
        # --------------------------------------------------------------
        last_s1_week = self._get_int(trade, "last_s1_week", 0)

        if hit_s1 and last_s1_week != week_id:
            stake = self._tranche(
                reserve, self.s1_ratio.value, dev_sma200, min_stake, max_stake
            )
            if stake > 0:
                self._set_if_changed(trade, "last_s1_week", week_id)
                self._set_if_changed(trade, "last_deploy_week", week_id)
                return stake, f"dca_s1_{week_id}"

        # --------------------------------------------------------------
        # IDLE RESERVE FALLBACK
        # Without this the reserve can grow forever, e.g. during a long
        # bear market where the weekly support keeps getting undercut.
        # --------------------------------------------------------------
        return self._deploy_idle_reserve(
            trade=trade,
            week_id=week_id,
            reserve=reserve,
            dev_sma200=dev_sma200,
            min_stake=min_stake,
            max_stake=max_stake,
        )

    # ------------------------------------------------------------------
    # WEEKLY BUDGET
    # ------------------------------------------------------------------
    def _weekly_budget(
        self,
        trade: Trade,
        current_time: datetime,
        week_id: int,
        pump: bool,
        min_stake: Optional[float],
        max_stake: float,
    ):
        """
        Monday 10:00 Europe/Vienna weekly contribution, with catch-up.

        The slot used to be one single exact hour. If the bot was
        restarting, had an open order, or happened to be taking profit at
        that very hour, the whole week (the buy AND the 8 EURC reserve) was
        silently lost forever. The slot is now "any time from Monday 10:00
        until the end of the ISO week, exactly once".
        """
        local_now = self._to_local(current_time)

        past_slot = (local_now.weekday() > self.buy_weekday_local) or (
            local_now.weekday() == self.buy_weekday_local
            and local_now.hour >= self.buy_hour_local
        )
        if not past_slot:
            return None

        last_budget_week = self._get_int(trade, "last_budget_week", 0)
        if last_budget_week == week_id:
            return None

        reserve = self._get_reserve(trade)

        # Refund a stale reservation from a previous week whose base buy
        # never actually filled (cancelled / expired order).
        planned_week = self._get_int(trade, "budget_planned_week", 0)
        planned_stake = self._get_float(trade, "budget_planned_stake", 0.0)
        if planned_stake > 0 and planned_week != week_id:
            logger.info(
                "%s: refunding %.2f %s of an unspent base buy from week %s.",
                trade.pair,
                planned_stake,
                self._quote_currency,
                planned_week,
            )
            reserve += planned_stake
            self._set_if_changed(trade, "budget_planned_stake", 0.0)
            self._set_if_changed(trade, "budget_planned_week", 0)

        budget = self.weekly_budget
        base_buy = self._base_buy_amount(pump)
        stake = min(base_buy, max_stake, self._free_stake())

        if min_stake is not None and stake < min_stake:
            # The base buy cannot be executed, so the ENTIRE weekly budget
            # goes to the reserve instead of disappearing from the plan.
            logger.info(
                "%s: base buy of %.2f is below min_stake - moving the full "
                "weekly budget of %.2f %s to the reserve.",
                trade.pair,
                stake,
                budget,
                self._quote_currency,
            )
            self._store_cash(trade, reserve=reserve + budget)
            self._set_if_changed(trade, "last_budget_week", week_id)
            return None

        # Reserve the unspent part now and reconcile it against the real
        # fill inside order_filled().
        self._store_cash(trade, reserve=reserve + max(0.0, budget - stake))
        self._set_if_changed(trade, "last_budget_week", week_id)
        self._set_if_changed(trade, "budget_planned_stake", float(stake))
        self._set_if_changed(trade, "budget_planned_week", week_id)

        return float(stake), f"dca_base_{week_id}"

    # ------------------------------------------------------------------
    # TAKE PROFIT
    # ------------------------------------------------------------------
    def _tp_extension_scale(self, dev_sma200: float) -> float:
        """
        Sell a small slice when barely overextended, the full fraction
        deep into mania. Linear between the soft TP threshold and
        `tp_scale_full_dev`.
        """
        if not self.tp_scale_with_extension.value:
            return 1.0

        lo = float(self.tp_soft_dev_above_sma200.value)
        hi = float(self.tp_scale_full_dev.value)
        floor = float(self.tp_scale_min_mult.value)

        if not np.isfinite(dev_sma200) or hi <= lo:
            return floor
        t = (float(dev_sma200) - lo) / (hi - lo)
        t = min(1.0, max(0.0, t))
        return floor + (1.0 - floor) * t

    def _take_profit(
        self,
        trade: Trade,
        week_id: int,
        tp_soft_signal: bool,
        tp_hard_signal: bool,
        sold_cycle: float,
        current_exit_rate: float,
        current_exit_profit: float,
        min_stake: Optional[float],
        near_cycle_high: bool = True,
        dev_sma200: float = float("nan"),
        current_time: Optional[datetime] = None,
    ):
        """
        Partial profit taking.

        Three fixes vs. the original:
        1. The sold fraction is a fraction of the POSITION, sized through
           _exit_stake().

           An earlier version of this comment claimed that returning
           `0.15 * stake_amount` released only ~10% of the coins at a +50%
           profit, and sized the exit off the current market value to
           "fix" it. That claim was wrong and was never checked against
           freqtrade: the conversion divides by the average entry rate, so
           a stake of 0.15 * stake_amount releases exactly 15% of the
           coins at any profit. Sizing off market value is what actually
           broke it, selling fraction * (1 + profit) of the position and
           silently failing altogether once that exceeded 100%.
        2. `last_tp_week` / `tp_cycle_sold` are only committed once the exit
           order actually FILLS, so a cancelled order no longer blocks the
           whole week while selling nothing.
        3. `current_exit_profit` is used instead of `current_profit` - it is
           the profit computed at the exit rate, which is what a partial
           exit will really get.
        """
        last_tp_week = self._get_int(trade, "last_tp_week", 0)
        if last_tp_week == week_id:
            return None

        # Gate 1: are we actually high in the cycle, or just locally
        # stretched? Without this the exits cluster at the start of an
        # uptrend, when every relative condition is easy to satisfy.
        if self.tp_require_cycle_high.value and not near_cycle_high:
            return None

        # Gate 2: a young position clears the profit threshold far too
        # easily, so there is nothing meaningful to realize yet.
        min_weeks = int(self.tp_min_position_weeks.value)
        if min_weeks > 0 and current_time is not None:
            try:
                age_days = (current_time - trade.open_date_utc).days
            except Exception:
                age_days = None
            if age_days is not None and age_days < min_weeks * 7:
                return None

        max_cycle = float(self.tp_max_cycle_fraction.value)
        if sold_cycle >= max_cycle:
            return None

        candidates = []
        if self.tp_hard_enable and tp_hard_signal:
            candidates.append(
                (
                    "tp_hard",
                    float(self.tp_hard_fraction.value),
                    float(self.tp_hard_min_profit.value),
                )
            )
        if self.tp_soft_enable and tp_soft_signal:
            candidates.append(
                (
                    "tp_soft",
                    float(self.tp_soft_fraction.value),
                    float(self.tp_soft_min_profit.value),
                )
            )

        try:
            position_amount = float(trade.amount)
            rate = float(current_exit_rate)
        except Exception:
            return None

        if position_amount <= 0 or rate <= 0:
            return None

        for name, raw_fraction, min_profit in candidates:
            if current_exit_profit < min_profit:
                continue

            fraction = raw_fraction * self._tp_extension_scale(dev_sma200)
            fraction = min(fraction, max_cycle - sold_cycle)
            if fraction <= 0:
                continue

            stake_to_sell = self._exit_stake(trade, fraction, rate, min_stake)
            if stake_to_sell <= 0:
                continue

            self._set_if_changed(trade, "tp_planned_fraction", float(fraction))
            self._set_if_changed(trade, "tp_planned_week", week_id)

            logger.info(
                "%s: %s - selling %.2f%% of the position (%.2f %s) "
                "at a profit of %.2f%%.",
                trade.pair,
                name,
                fraction * 100.0,
                stake_to_sell,
                self._quote_currency,
                current_exit_profit * 100.0,
            )
            return -float(stake_to_sell), f"{name}_{week_id}"

        return None

    # ------------------------------------------------------------------
    # IDLE RESERVE FALLBACK
    # ------------------------------------------------------------------
    def _deploy_idle_reserve(
        self,
        trade: Trade,
        week_id: int,
        reserve: float,
        dev_sma200: float,
        min_stake: Optional[float],
        max_stake: float,
    ):
        last_deploy_week = self._get_int(trade, "last_deploy_week", 0)
        if last_deploy_week == 0:
            # Nothing deployed yet - anchor on the first week we observed.
            self._set_if_changed(trade, "last_deploy_week", week_id)
            return None

        idle_weeks = self._weeks_between(last_deploy_week, week_id)
        if idle_weeks < int(self.reserve_idle_weeks.value):
            return None

        stake = self._tranche(
            reserve, self.reserve_idle_ratio.value, dev_sma200, min_stake, max_stake
        )
        if stake <= 0:
            return None

        logger.info(
            "%s: reserve idle for %d weeks - deploying a fallback tranche "
            "of %.2f %s.",
            trade.pair,
            idle_weeks,
            stake,
            self._quote_currency,
        )
        self._set_if_changed(trade, "last_deploy_week", week_id)
        return float(stake), f"dca_idle_{week_id}"

    @staticmethod
    def _weeks_between(week_id_a: int, week_id_b: int) -> int:
        """Approximate number of ISO weeks between two `_week_id` values."""
        year_a, week_a = divmod(int(week_id_a), 100)
        year_b, week_b = divmod(int(week_id_b), 100)
        return (year_b - year_a) * 52 + (week_b - week_a)

    # ------------------------------------------------------------------
    # FILLED ORDER ACCOUNTING
    # ------------------------------------------------------------------
    def order_filled(
        self,
        pair: str,
        trade: Trade,
        order: Order,
        current_time: datetime,
        **kwargs,
    ) -> None:
        tag = order.ft_order_tag or ""
        side = order.ft_order_side or ""

        reserve = self._get_reserve(trade)
        profit_bank = self._get_bank(trade)

        week_id = self._week_id(current_time)

        # --------------------------------------------------------------
        # FIRST EVER MONDAY ENTRY
        # Seed the weekly reserve and adopt a reserve that survived an
        # earlier (manually closed / reset) trade. Without the mirror the
        # entire accumulated reserve was lost whenever the trade closed.
        # --------------------------------------------------------------
        if (
            tag == "initial_monday"
            and side == trade.entry_side
            and trade.nr_of_successful_entries == 1
        ):
            carried = self._mirror_load().get(pair, {})
            if carried:
                reserve = max(reserve, float(carried.get("reserve_eur", 0.0) or 0.0))
                profit_bank = max(
                    profit_bank, float(carried.get("profit_bank_eur", 0.0) or 0.0)
                )
                logger.info(
                    "%s: adopted a carried-over reserve of %.2f %s "
                    "(bank %.2f %s).",
                    pair,
                    reserve,
                    self._quote_currency,
                    profit_bank,
                    self._quote_currency,
                )

            # Derive the reserve increment from what was REALLY spent, so
            # the pump flag can never be evaluated inconsistently twice.
            spent = self._spent_quote(trade, order)
            reserve += max(0.0, self.weekly_budget - spent)

            self._store_cash(trade, reserve=reserve, profit_bank=profit_bank)
            self._set_if_changed(trade, "last_budget_week", week_id)
            self._set_if_changed(trade, "last_deploy_week", week_id)
            return

        # --------------------------------------------------------------
        # WEEKLY BASE BUY
        # Reconcile the reservation made at signal time against the amount
        # that was really spent (slippage / partial fills).
        # --------------------------------------------------------------
        if side == trade.entry_side and tag.startswith("dca_base_"):
            planned = self._get_float(trade, "budget_planned_stake", 0.0)
            spent = self._spent_quote(trade, order)

            reserve += max(0.0, planned - spent)

            self._store_cash(trade, reserve=reserve)
            self._set_if_changed(trade, "budget_planned_stake", 0.0)
            self._set_if_changed(trade, "budget_planned_week", 0)
            return

        # --------------------------------------------------------------
        # SUPPORT / FALLBACK BUYS
        # Deduct the ACTUAL filled EURC value from the reserve.
        # --------------------------------------------------------------
        if side == trade.entry_side and (
            tag.startswith("dca_s1_")
            or tag.startswith("dca_s2_")
            or tag.startswith("dca_idle_")
        ):
            spent = self._spent_quote(trade, order)
            self._store_cash(trade, reserve=reserve - spent)
            return

        # --------------------------------------------------------------
        # TAKE PROFITS
        # Split the NET proceeds between the profit bank (never redeployed
        # into BTC) and the buy reserve. The original fed 100% of every TP
        # straight back into buying, which is a rebalance, not profit
        # realization.
        # --------------------------------------------------------------
        if side == trade.exit_side and (
            tag.startswith("tp_soft_") or tag.startswith("tp_hard_")
        ):
            proceeds = self._net_sell_proceeds(trade, order)
            bank_share = max(0.0, min(1.0, float(self.tp_profit_bank_ratio.value)))

            profit_bank += proceeds * bank_share
            reserve += proceeds * (1.0 - bank_share)

            self._store_cash(trade, reserve=reserve, profit_bank=profit_bank)

            planned_week = self._get_int(trade, "tp_planned_week", 0)
            planned_fraction = self._get_float(trade, "tp_planned_fraction", 0.0)

            if planned_week == week_id and planned_fraction > 0:
                sold_cycle = self._get_float(trade, "tp_cycle_sold", 0.0)
                sold_cycle = min(
                    float(self.tp_max_cycle_fraction.value),
                    sold_cycle + planned_fraction,
                )
                self._set_if_changed(trade, "tp_cycle_sold", float(sold_cycle))
                # Only block further TPs for this week once one has filled.
                self._set_if_changed(trade, "last_tp_week", week_id)

            self._set_if_changed(trade, "tp_planned_fraction", 0.0)
            self._set_if_changed(trade, "tp_planned_week", 0)
            return
