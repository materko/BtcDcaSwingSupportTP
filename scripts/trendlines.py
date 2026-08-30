#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real trendlines: a straight line fitted through confirmed swing pivots,
kept only if enough pivots actually touch it.

This is NOT an EMA trend filter. A line is anchored on two confirmed
pivots, extended forward, and every other pivot within `tolerance` of it
counts as a touch. Lines with fewer than `min_touches` are discarded, so
only structure the market has respected repeatedly survives.

No lookahead anywhere:
  * pivots are confirmed only `right` bars after they form
  * a line is only ever built from pivots already confirmed at that bar
  * the line is then extended FORWARD; it is never refitted backwards

    python scripts/trendlines.py --pair BTC_USDT --timeframe 1d
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "user_data" / "strategies"))
from trendline_util import confirmed_pivots, fit_lines  # noqa: E402


def analyse(pair: str, timeframe: str, tolerance: float, min_touches: int,
            lookback: int, left: int, right: int) -> None:
    df = pd.read_feather(Path("user_data/data/binance") / f"{pair}-{timeframe}.feather")
    df = df.reset_index(drop=True)
    n = len(df)

    for kind, series, want_support in (
        ("SUPPORT", df["low"].to_numpy(), True),
        ("RESISTANCE", df["high"].to_numpy(), False),
    ):
        idx, val, known = confirmed_pivots(series, left, right, low=want_support)
        line, slope, touch, grad = fit_lines(
            idx, val, known, n, tolerance=tolerance, min_touches=min_touches,
            lookback=lookback, want_support=want_support,
        )
        have = ~np.isnan(line)
        print(f"\n{kind}  {pair} {timeframe}")
        print(f"  confirmed pivots      {len(idx)}")
        print(f"  bars with a valid line{np.sum(have):>7}  "
              f"({np.sum(have)/n:.0%} of {n})")
        if not np.any(have):
            print("  no line ever reached the touch requirement")
            continue
        print(f"  touches  min {touch[have].min()}  "
              f"median {int(np.median(touch[have]))}  max {touch[have].max()}")
        rising = np.sum(slope[have] > 0) / np.sum(have)
        print(f"  rising                {rising:.0%} of the time")

        # A sloped line changes value every bar, so identify it by its
        # GRADIENT, not by the level.
        segs, cur = [], None
        for i in range(n):
            key = (round(grad[i], 8), touch[i]) if have[i] else None
            if key != cur:
                if key is not None:
                    segs.append(i)
                cur = key
        print(f"  distinct lines        {len(segs)}")
        print(f"  avg bars per line     {np.sum(have)/max(len(segs),1):.0f}")
        for i in segs[-3:]:
            print(f"    from {df['date'].iloc[i].date()}  "
                  f"level {line[i]:>10,.0f}  slope {slope[i]:>+6.2f}%/bar  "
                  f"touches {touch[i]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="BTC_USDT")
    ap.add_argument("--timeframe", default="1d")
    ap.add_argument("--tolerance", type=float, default=0.015,
                    help="how close a pivot must be to count as a touch")
    ap.add_argument("--min-touches", type=int, default=4)
    ap.add_argument("--lookback", type=int, default=10,
                    help="how many recent pivots to consider as anchors")
    ap.add_argument("--left", type=int, default=2)
    ap.add_argument("--right", type=int, default=2)
    a = ap.parse_args(argv)
    analyse(a.pair, a.timeframe, a.tolerance, a.min_touches, a.lookback,
            a.left, a.right)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
