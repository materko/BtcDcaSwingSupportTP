#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Separate the two things a strategy gets paid for.

Comparing against plain weekly DCA answers "did I do better than the
simplest thing?", but it confounds two effects whenever the strategy
sizes its buys differently: the SIGNAL (when it bought and sold) and the
DEPLOYMENT PACE (how much capital was in the market, and how early).
On an asset that rose 16x over the period, pace alone can dominate
everything the signal did.

The no-sell twin removes the confound. It takes the strategy's own buys,
at its own timestamps and its own sizes, and simply never sells. Same
capital, same pace, same entry timing - the only difference is the exits.
So:

    strategy vs twin       what the SELLING was worth
    twin vs weekly DCA     what the deployment pace was worth
    lump sum               the ceiling for deploying everything at once

    python scripts/no-sell-twin.py user_data/bt/CrW30Free.zip
"""

from __future__ import annotations

import argparse
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
cv = import_module("compare-variants")

FEE = cv.FEE


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("exports", nargs="+")
    ap.add_argument("--pair-slug", default="BTC_USDT")
    ap.add_argument("--weekly", type=float, default=26.0)
    ap.add_argument("--wallet", type=float, default=12000.0)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2026-08-01")
    a = ap.parse_args(argv)

    px = pd.read_feather(Path(f"user_data/data/binance/{a.pair_slug}-1h.feather"))
    px = px[(px["date"] >= a.start) & (px["date"] < a.end)].reset_index(drop=True)
    first, final = float(px["close"].iloc[0]), float(px["close"].iloc[-1])

    base = cv.baseline(px, a.weekly)
    b_val = (float(base["cum_btc"].iloc[-1]) * final
             + a.wallet - float(base["cum_spent"].iloc[-1]))
    lump = a.wallet / first * (1 - FEE) * final

    print(f"\n{a.pair_slug}  {a.start} to {a.end}   "
          f"price {first:,.0f} -> {final:,.0f} ({final / first - 1:+.0%})")
    print(f"{'reference':<26}{'value':>11}")
    print(f"{'plain weekly DCA':<26}{b_val:>11,.0f}")
    print(f"{'lump sum on day one':<26}{lump:>11,.0f}")
    print()
    print(f"{'variant':<20}{'buys':>6}{'sells':>6}{'deployed':>11}"
          f"{'strategy':>11}{'no-sell twin':>14}{'selling':>10}{'vs DCA':>9}")
    print("-" * 87)

    for f in a.exports:
        p = Path(f)
        if not p.exists():
            print(f"  {p.stem}: missing", file=sys.stderr)
            continue
        d = cv.orders_of(p)
        end = pd.Timestamp(a.end, tz="UTC")
        d = d[d.date <= end]
        buys = d[d.side == "buy"]

        btc, cash = cv.state_at(d, end, a.wallet)
        val = btc * final + cash

        # The twin: the same buys, in the same order, never selling -
        # but FUNDED. A strategy that recycles sale proceeds buys far more
        # than its wallet holds (CrW30Fix cycles 1.9M through a 12,000
        # account), and replaying those buys with no sells to pay for them
        # is not a strategy, it is an overdraft. Each buy is therefore cut
        # to whatever cash is left, and once the cash is gone the twin
        # simply holds.
        t_btc, t_cash, skipped = 0.0, a.wallet, 0
        for _, o in buys.iterrows():
            if t_cash <= 0:
                skipped += 1
                continue
            spend = min(float(o["cost"]), t_cash)
            if spend < float(o["cost"]):
                skipped += 1
            t_btc += spend / float(o["price"]) * (1 - FEE)
            t_cash -= spend
        t_val = t_btc * final + t_cash
        mark = "*" if skipped else " "

        print(f"{p.stem:<20}{len(buys):>6}{int((d.side == 'sell').sum()):>6}"
              f"{buys['cost'].sum():>11,.0f}{val:>11,.0f}{t_val:>13,.0f}{mark}"
              f"{val / t_val - 1:>+9.1%}{val / b_val - 1:>+8.1%}")
    print()
    print("* the twin ran out of cash: those buys were only affordable because")
    print("  the strategy had sold first, so its own no-sell twin cannot make")
    print("  all of them, and its value is an upper bound rather than a result.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
