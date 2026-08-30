#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Channels: a support line and a resistance line that are valid at the same
time form a tunnel. Measures what happens when price leaves it.

A channel is only counted once price has actually traded INSIDE it for a
while - two unrelated lines that happen to be valid together are not a
channel. Each channel is classified by what its two slopes do:

    rising / falling   both lines lean the same way, roughly parallel
    wedge              the lines converge
    broadening         the lines diverge
    flat               neither line leans much

A breakout is a close beyond a line by more than `buffer`. The question
this script answers is whether that break carries any information, which
is measured as the forward return at 30 and 90 days - separately for
upward and downward breaks, and against the base rate over the same
sample so "up-breaks are followed by gains" cannot be an artefact of BTC
simply going up.

    python scripts/channels.py --pair BTC_USDT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "user_data" / "strategies"))
from trendline_util import confirmed_pivots, fit_lines  # noqa: E402


def build_channels(df, *, tolerance, min_touches, lookback, min_inside, buffer):
    lo, hi, cl = (df[c].to_numpy() for c in ("low", "high", "close"))
    n = len(df)

    s_idx, s_val, s_known = confirmed_pivots(lo, 2, 2, low=True)
    r_idx, r_val, r_known = confirmed_pivots(hi, 2, 2, low=False)
    sup, sup_slope, sup_t, sup_m = fit_lines(
        s_idx, s_val, s_known, n, tolerance=tolerance, min_touches=min_touches,
        lookback=lookback, want_support=True)
    res, res_slope, res_t, res_m = fit_lines(
        r_idx, r_val, r_known, n, tolerance=tolerance, min_touches=min_touches,
        lookback=lookback, want_support=False)

    inside = np.zeros(n, dtype=int)
    run = 0
    events = []
    armed = False
    start = 0

    for i in range(n):
        u, d = res[i], sup[i]
        ok = np.isfinite(u) and np.isfinite(d) and u > d
        if not ok:
            run, armed = 0, False
            continue

        if d <= cl[i] <= u:
            run += 1
            if run >= min_inside and not armed:
                armed, start = True, i
        else:
            if armed:
                up = cl[i] > u * (1 + buffer)
                dn = cl[i] < d * (1 - buffer)
                if up or dn:
                    width = (u - d) / ((u + d) / 2)
                    ms, mr = sup_m[i], res_m[i]
                    # classify by what the two slopes do
                    conv = (mr - ms)
                    if abs(ms) < 1e-9 and abs(mr) < 1e-9:
                        kind = "flat"
                    elif conv < -1e-9:
                        kind = "wedge"
                    elif conv > 1e-9 and np.sign(ms) != np.sign(mr):
                        kind = "broadening"
                    elif ms > 0 and mr > 0:
                        kind = "rising"
                    elif ms < 0 and mr < 0:
                        kind = "falling"
                    else:
                        kind = "broadening"
                    events.append({
                        "i": i, "date": df["date"].iloc[i], "dir": "up" if up else "down",
                        "kind": kind, "price": cl[i], "width": width,
                        "bars_inside": run, "start": start,
                        "upper": u, "lower": d,
                        "touches": int(min(sup_t[i], res_t[i])),
                    })
                run, armed = 0, False
            else:
                run = 0
        inside[i] = 1 if ok and d <= cl[i] <= u else 0

    return events, inside, sup, res


def fwd(cl, i, days):
    j = min(len(cl) - 1, i + days)
    return cl[j] / cl[i] - 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="BTC_USDT")
    ap.add_argument("--timeframe", default="1d")
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2026-08-01")
    ap.add_argument("--tolerance", type=float, default=0.015)
    ap.add_argument("--min-touches", type=int, default=3)
    ap.add_argument("--lookback", type=int, default=12)
    ap.add_argument("--min-inside", type=int, default=10,
                    help="bars price must trade inside before a break counts")
    ap.add_argument("--buffer", type=float, default=0.01)
    a = ap.parse_args(argv)

    df = pd.read_feather(Path("user_data/data/binance")
                         / f"{a.pair}-{a.timeframe}.feather")
    df = df[(df["date"] >= a.start) & (df["date"] < a.end)].reset_index(drop=True)
    cl = df["close"].to_numpy()

    ev, inside, sup, res = build_channels(
        df, tolerance=a.tolerance, min_touches=a.min_touches,
        lookback=a.lookback, min_inside=a.min_inside, buffer=a.buffer)

    both = np.isfinite(sup) & np.isfinite(res) & (res > sup)
    print(f"{a.pair} {a.timeframe}  {a.start}..{a.end}   {len(df)} bars")
    print(f"  bars with both lines valid   {both.sum():>5}  ({both.mean():.0%})")
    print(f"  bars trading inside a tunnel {inside.sum():>5}  ({inside.mean():.0%})")
    print(f"  breakouts                    {len(ev):>5}")
    if not ev:
        print("\n  nothing to measure")
        return 0

    base30 = np.mean([fwd(cl, i, 30) for i in range(len(cl) - 30)])
    base90 = np.mean([fwd(cl, i, 90) for i in range(len(cl) - 90)])
    print(f"\n  base rate over the sample:  30d {base30:>+7.1%}   90d {base90:>+7.1%}")

    e = pd.DataFrame(ev)
    e["r30"] = [fwd(cl, i, 30) for i in e["i"]]
    e["r90"] = [fwd(cl, i, 90) for i in e["i"]]

    print(f"\n  {'direction':<10}{'n':>4}{'30d avg':>10}{'vs base':>9}"
          f"{'90d avg':>10}{'vs base':>9}{'30d win':>9}")
    for d, g in e.groupby("dir"):
        print(f"  {d:<10}{len(g):>4}{g.r30.mean():>+10.1%}{g.r30.mean()-base30:>+9.1%}"
              f"{g.r90.mean():>+10.1%}{g.r90.mean()-base90:>+9.1%}"
              f"{(g.r30 > 0).mean():>8.0%}")

    print(f"\n  {'shape':<12}{'dir':<6}{'n':>4}{'30d avg':>10}{'90d avg':>10}")
    for (k, d), g in e.groupby(["kind", "dir"]):
        if len(g) < 2:
            continue
        print(f"  {k:<12}{d:<6}{len(g):>4}{g.r30.mean():>+10.1%}{g.r90.mean():>+10.1%}")

    print(f"\n  every breakout")
    print(f"  {'date':<12}{'dir':<6}{'shape':<12}{'price':>10}{'width':>8}"
          f"{'in':>5}{'30d':>9}{'90d':>9}")
    for _, r in e.iterrows():
        print(f"  {r.date.date()!s:<12}{r['dir']:<6}{r['kind']:<12}{r.price:>10,.0f}"
              f"{r.width:>7.1%}{r.bars_inside:>5}{r.r30:>+9.1%}{r.r90:>+9.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
