#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export price + every valid trendline as JSON for the chart artifact.

fit_lines() keeps only the single best line at each bar, because the
strategy has to make one decision. For a chart you want to see every line
that currently qualifies, so this walks the same pivots and collects them
all, de-duplicated by gradient.

    python scripts/export-trendline-chart.py --pair BTC_USDT
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "user_data" / "strategies"))
from trendline_util import confirmed_pivots, fit_channels, fit_lines  # noqa: E402


def all_lines(idx, val, known, n_bars, *, tolerance, min_touches, lookback,
              want_support, max_extend):
    """Every qualifying line, as (start_bar, end_bar, m, c, touches)."""
    out = []
    seen = set()
    events = sorted(set(known.tolist()))

    for bar in events:
        avail = np.where(known <= bar)[0]
        if len(avail) < min_touches:
            continue
        avail = avail[-lookback:]

        for a in range(len(avail)):
            for b in range(a + 1, len(avail)):
                i1, i2 = avail[a], avail[b]
                x1, y1 = idx[i1], val[i1]
                x2, y2 = idx[i2], val[i2]
                if x2 == x1:
                    continue
                m = (y2 - y1) / (x2 - x1)
                c = y1 - m * x1
                proj = m * idx[avail] + c
                with np.errstate(divide="ignore", invalid="ignore"):
                    rel = (val[avail] - proj) / np.where(proj != 0, proj, np.nan)
                touches = int(np.sum(np.abs(rel) <= tolerance))
                violated = (
                    bool(np.any(rel < -tolerance * 2)) if want_support
                    else bool(np.any(rel > tolerance * 2))
                )
                if violated or touches < min_touches:
                    continue
                # only the direction that means something
                if want_support and m <= 0:
                    continue
                if not want_support and m >= 0:
                    continue

                key = (round(m, 6), round(c, 2))
                if key in seen:
                    continue
                seen.add(key)

                start = int(x1)
                end = min(n_bars - 1, bar + max_extend)
                touching = [int(idx[k]) for k in avail
                            if abs(rel[list(avail).index(k)]) <= tolerance]
                out.append({
                    "x0": start, "y0": float(m * start + c),
                    "x1": end, "y1": float(m * end + c),
                    "touches": touches,
                    "from": int(bar),
                    "pivots": touching,
                })
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="BTC_USDT")
    ap.add_argument("--timeframe", default="1d")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2026-08-01")
    ap.add_argument("--tolerance", type=float, default=0.015)
    ap.add_argument("--min-touches", type=int, default=3)
    ap.add_argument("--lookback", type=int, default=12)
    ap.add_argument("--max-extend", type=int, default=120)
    ap.add_argument("--out", default="user_data/plot/trendlines.json")
    a = ap.parse_args(argv)

    df = pd.read_feather(Path("user_data/data/binance")
                         / f"{a.pair}-{a.timeframe}.feather")
    df = df[(df["date"] >= a.start) & (df["date"] < a.end)].reset_index(drop=True)
    n = len(df)
    lo, hi = df["low"].to_numpy(), df["high"].to_numpy()

    payload = {
        "pair": a.pair.replace("_", "/"),
        "timeframe": a.timeframe,
        "tolerance": a.tolerance,
        "minTouches": a.min_touches,
        "dates": [d.strftime("%Y-%m-%d") for d in df["date"]],
        "open": df["open"].round(2).tolist(),
        "high": df["high"].round(2).tolist(),
        "low": df["low"].round(2).tolist(),
        "close": df["close"].round(2).tolist(),
        "lines": {},
        "pivots": {},
    }

    for kind, series, sup in (("support", lo, True), ("resistance", hi, False)):
        idx, val, known = confirmed_pivots(series, 2, 2, low=sup)
        payload["pivots"][kind] = [
            {"x": int(i), "y": float(v)} for i, v in zip(idx, val)
        ]
        payload["lines"][kind] = all_lines(
            idx, val, known, n,
            tolerance=a.tolerance, min_touches=a.min_touches,
            lookback=a.lookback, want_support=sup, max_extend=a.max_extend,
        )
        print(f"{kind:<11} pivots {len(idx):>4}   lines {len(payload['lines'][kind]):>5}")

    # ---- channels: ONE gradient, two rails, price contained between them ----
    chans = fit_channels(
        lo, hi, df["close"].to_numpy(),
        tolerance=a.tolerance * 1.3, min_touches=2, lookback=10,
        max_extend=90,
    )
    # Heavily overlapping channels say the same thing; keep the best of
    # each cluster so the chart shows distinct structures.
    chans.sort(key=lambda c: (-(c["touchLo"] + c["touchHi"]), -(c["x1"] - c["x0"])))
    kept = []
    for c in chans:
        span = c["x1"] - c["x0"]
        if any(min(c["x1"], k["x1"]) - max(c["x0"], k["x0"]) > span * 0.5
               for k in kept):
            continue
        kept.append(c)
    payload["channels"] = kept
    print(f"{'channels':<11} found {len(chans):>4}   distinct {len(kept):>4}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload), encoding="utf-8")
    print(f"\nwrote {out}  ({out.stat().st_size/1024:.0f} KB, {n} bars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
