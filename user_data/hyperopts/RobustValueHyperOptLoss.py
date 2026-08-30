# -*- coding: utf-8 -*-
"""
Hyperopt loss for a single never-closing accumulation position.

Every built-in loss assumes many trades. These strategies hold ONE trade
for the whole backtest, so Sharpe, Sortino and Calmar get a single return
sample and trade-duration losses actively punish the design.

`OnlyProfit` does run, but it scores the portfolio at exactly one BTC
price - whatever the last candle happened to print - and that single
number decides whether selling more or selling less looks better. Every
comparison in this project has shown that ranking flips with the closing
price, so optimising against it just fits the endpoint.

This loss instead splits the result into BTC held and cash realised, then
values the portfolio across a spread of terminal prices and takes the
GEOMETRIC mean. A parameter set has to be decent everywhere: being
brilliant at one price and terrible at another is punished, because the
geometric mean collapses toward the worst case.


WARNING - READ BEFORE USING
---------------------------
Freqtrade computes indicators ONCE before the epochs unless you pass
`--analyze-per-epoch` (hyperopt_optimizer.py: `if not self.analyze_per_epoch`).
Any parameter that feeds populate_indicators is therefore varied by the
optimiser but never actually applied - it looks optimised and is not.

In BtcDcaSwingHybrid, 10 of the 25 sell parameters feed the indicators
(tp_soft/hard_dev_above_sma200, the RSI thresholds, tp_cycle_reset_*,
tp_cycle_high_*). A run without --analyze-per-epoch reported 192.98% for
a set that re-backtested at 181.02%.

So either pass --analyze-per-epoch, or restrict `optimize=True` to the
parameters used only at execution time.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
from pandas import DataFrame

from freqtrade.optimize.hyperopt import IHyperOptLoss

# Terminal prices to score against, as multiples of the final backtest
# price: a deep bear, today, and a run to new highs.
PRICE_MULTIPLES = (0.6, 1.0, 1.5, 2.0, 3.0)

FEE = 0.001


def _btc_and_cash(results: DataFrame) -> tuple[float, float]:
    """Base held and quote realised, from the raw order stream.

    The final force_exit is Freqtrade's synthetic liquidation, not a
    decision the strategy made, so it is excluded - otherwise every
    parameter set ends flat and the split carries no information.
    """
    base = quote = 0.0
    for orders in results.get("orders", []):
        if not isinstance(orders, (list, tuple)):
            continue
        for o in orders:
            tag = (o.get("ft_order_tag") or "") if isinstance(o, dict) else ""
            if tag.startswith("force_exit"):
                continue
            side = o.get("ft_order_side")
            amount = float(o.get("amount") or 0.0)
            cost = float(o.get("cost") or 0.0)
            if side == "buy":
                base += amount * (1 - FEE)
                quote -= cost
            elif side == "sell":
                base -= amount
                quote += cost * (1 - FEE)
    return base, quote


class RobustValueHyperOptLoss(IHyperOptLoss):
    @staticmethod
    def hyperopt_loss_function(
        *,
        results: DataFrame,
        trade_count: int,
        min_date: datetime,
        max_date: datetime,
        config: dict[str, Any],
        processed: dict[str, DataFrame],
        backtest_stats: dict[str, Any],
        starting_balance: float,
        **kwargs,
    ) -> float:
        if results is None or len(results) == 0:
            return 1e6

        try:
            base, quote = _btc_and_cash(results)
        except Exception:
            base, quote = 0.0, 0.0

        # Fall back to plain profit if the order stream was not usable.
        if base == 0.0 and quote == 0.0:
            total = float(backtest_stats.get("profit_total_abs", 0.0) or 0.0)
            return -total / max(starting_balance, 1.0)

        final_price = 0.0
        for df in processed.values():
            if df is not None and len(df):
                final_price = float(df["close"].iloc[-1])
                break
        if final_price <= 0:
            return 1e6

        # `quote` is negative by the amount still deployed in BTC; adding
        # the contributions back would need the strategy's own plan, so
        # score the portfolio value and let the constant offset cancel
        # across epochs - it is identical for every parameter set.
        values = [base * final_price * m + quote for m in PRICE_MULTIPLES]

        floor = 1.0
        shifted = [max(v, floor) for v in values]
        score = float(np.exp(np.mean(np.log(shifted))))

        return -score / max(starting_balance, 1.0)
