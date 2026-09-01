#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare a strategy against plain weekly DCA inside a single time window.

compare-variants.py always measures to the end of the full dataset, which
is the right question for a bot run through a whole cycle. This one asks
the other question: if the bot runs for ONE year, what does it end with
versus simply buying every Monday over the same year?

    python scripts/window-compare.py user_data/bt/y_20220101-20230101.zip \
        --start 2022-01-01 --end 2023-01-01 --wallet 2000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module

cv = import_module("compare-variants")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("exports", nargs="+")
    ap.add_argument("--pair-slug", default="BTC_USDT")
    ap.add_argument("--weekly", type=float, default=26.0)
    ap.add_argument("--wallet", type=float, default=2000.0)
    a = ap.parse_args(argv)

    print(f"{'window':<24}{'BTC move':>10}{'sells':>7}{'strategy':>11}"
          f"{'plain DCA':>11}{'edge':>9}")
    print("-" * 72)
    for f in a.exports:
        p = Path(f)
        if not p.exists():
            print(f"  {p.stem}: missing", file=sys.stderr)
            continue
        # window is encoded in the filename: y_YYYYMMDD-YYYYMMDD
        rng = p.stem.split("_")[-1]
        s_raw, e_raw = rng.split("-")
        start = f"{s_raw[:4]}-{s_raw[4:6]}-{s_raw[6:]}"
        end = f"{e_raw[:4]}-{e_raw[4:6]}-{e_raw[6:]}"

        px = pd.read_feather(Path(f"user_data/data/binance/{a.pair_slug}-1h.feather"))
        px = px[(px["date"] >= start) & (px["date"] < end)].reset_index(drop=True)
        final = float(px["close"].iloc[-1])
        move = final / float(px["close"].iloc[0]) - 1

        base = cv.baseline(px, a.weekly)
        b_btc = float(base["cum_btc"].iloc[-1])
        b_cash = a.wallet - float(base["cum_spent"].iloc[-1])
        b_val = b_btc * final + b_cash

        d = cv.orders_of(p)
        btc, cash = cv.state_at(d, pd.Timestamp(end, tz="UTC"), a.wallet)
        val = btc * final + cash
        sells = int((d.side == "sell").sum())
        print(f"{rng:<24}{move:>+9.0%}{sells:>7}{val:>11,.0f}{b_val:>11,.0f}"
              f"{val / b_val - 1:>+8.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
