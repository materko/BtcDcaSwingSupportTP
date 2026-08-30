# -*- coding: utf-8 -*-
"""
BtcSwingTrader
==============

The same machinery as BtcDcaSwingHybrid, retuned for someone who runs the
bot for about a YEAR rather than through a whole cycle.

Why it exists: measured over eight one-year windows, the accumulation
settings never engage. The take-profit needs +30% on the average cost
basis, and a position that starts from zero only gets there in a strong
bull. In five of eight years it sold nothing at all, so the strategy was
indistinguishable from plain DCA - differences under 0.2% of the wallet
in most years, and the result was set entirely by what BTC did.

    window   phase                v4b    plain DCA
    2019     recovery           2,189       2,193
    2020     covid + bull       4,276       4,625
    2021     cycle top          2,064       2,027
    2022     full bear          1,543       1,542
    2023     recovery           2,725       2,728
    2024     bull to ATH        2,651       2,677
    2025     ATH then fade      1,827       1,828
    last 12m drawdown           1,675       1,676

So this variant lowers every threshold that gates an exit, to see whether
acting faster protects capital in a down year or just churns. Nothing
structural changes - only the numbers below.

The trade-off is deliberate and is the same one measured all through this
project: selling sooner helps when price falls and costs when it rises.
"""

from __future__ import annotations

import logging

from BtcDcaSwingHybrid import BtcDcaSwingHybrid

logger = logging.getLogger(__name__)


class BtcSwingTrader(BtcDcaSwingHybrid):
    # ------------------------------------------------------------------
    # FAST EXITS
    # ------------------------------------------------------------------
    def bot_start(self, **kwargs) -> None:
        super().bot_start(**kwargs)

        # Reachable inside a year instead of inside a cycle.
        self.tp_soft_min_profit.value = 0.10          # was 0.30
        self.tp_hard_min_profit.value = 0.25          # was 0.50

        # Overheat, judged on a one-year scale rather than a cycle one.
        self.tp_soft_dev_above_sma200.value = 0.10    # was 0.20
        self.tp_hard_dev_above_sma200.value = 0.25    # was 0.40
        self.tp_soft_rsi_1d.value = 65.0              # was 70
        self.tp_hard_rsi_1d.value = 72.0              # was 78
        self.tp_soft_rsi_1w.value = 55.0              # was 60
        self.tp_hard_rsi_1w.value = 62.0              # was 70

        # A cycle-high gate is meaningless over twelve months: the window
        # rarely contains a cycle high at all, so it would block every exit.
        self.tp_require_cycle_high.value = False
        self.tp_min_position_weeks.value = 0

        # The cycle has to be able to re-arm inside the year.
        self.tp_cycle_reset_days.value = 7            # was 21
        self.tp_cycle_reset_dev.value = 0.05          # was 0.00

        # Room to actually de-risk, and keep the proceeds as cash rather
        # than feeding them straight back into BTC.
        self.tp_max_cycle_fraction.value = 0.50       # was 0.35
        self.tp_profit_bank_ratio.value = 0.75        # was 0.50

        logger.info(
            "%s running the one-year trading profile: soft TP at +%.0f%% profit "
            "and %.0f%% above the 200D SMA, cycle re-arms after %d days.",
            (self.config.get("exchange", {}).get("pair_whitelist") or ["?"])[0],
            self.tp_soft_min_profit.value * 100,
            self.tp_soft_dev_above_sma200.value * 100,
            int(self.tp_cycle_reset_days.value),
        )
