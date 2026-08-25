#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Partial take profit vs. selling the WHOLE position and restarting DCA.

This is a deliberately simplified model, not the Freqtrade strategy: it
buys the weekly contribution every Monday and evaluates the exit rule at
the same weekly slot. Support buys, the reserve and the pump-reduced base
buy are all left out. That makes the absolute numbers differ from a real
backtest - but every variant runs through the SAME model, so the
comparison between exit rules is apples to apples.

    python scripts/exit-study.py --pair BTC_USDT --weekly 26
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo

FEE = 0.001
VIENNA = ZoneInfo("Europe/Vienna")


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    ag = gain.ewm(alpha=1 / period, adjust=False).mean()
    al = loss.ewm(alpha=1 / period, adjust=False).mean()
    r = 100 - (100 / (1 + ag / al.replace(0, np.nan)))
    r = r.mask((al == 0) & (ag > 0), 100.0)
    return r.fillna(50.0)


def build(pair: str, start: str, end: str) -> pd.DataFrame:
    """Weekly decision points carrying the daily/weekly signal context."""
    base = Path("user_data/data/binance")
    h1 = pd.read_feather(base / f"{pair}-1h.feather")
    d1 = pd.read_feather(base / f"{pair}-1d.feather").set_index("date")

    d1["sma200"] = d1["close"].rolling(200).mean()
    d1["dev"] = d1["close"] / d1["sma200"] - 1
    d1["rsi"] = rsi(d1["close"])
    d1["cycle_high"] = d1["close"].rolling(730, min_periods=30).max()
    d1["near_high"] = d1["close"] / d1["cycle_high"]

    w = d1.resample("W-MON", label="left", closed="left").agg(
        {"close": "last", "high": "max", "low": "min"}
    ).dropna(subset=["close"])
    w["rsi_w"] = rsi(w["close"])
    d1["rsi_w"] = w["rsi_w"].shift(1).reindex(d1.index, method="ffill")

    # only completed days feed a decision
    ctx = d1[["dev", "rsi", "rsi_w", "near_high"]].shift(1)

    loc = h1["date"].dt.tz_convert(VIENNA)
    iso = loc.dt.isocalendar()
    h1 = h1.assign(wk=iso.year * 100 + iso.week)
    slots = h1[(loc.dt.weekday == 0) & (loc.dt.hour == 10)].drop_duplicates("wk")
    slots = slots[(slots["date"] >= start) & (slots["date"] < end)].reset_index(drop=True)

    joined = ctx.reindex(slots["date"].to_numpy(), method="ffill")
    for c in ctx.columns:
        slots[c] = joined[c].to_numpy()
    return slots


def simulate(slots: pd.DataFrame, weekly: float, mode: str, *,
             soft_dev=0.20, soft_rsi=70.0, soft_rsi_w=60.0, soft_profit=0.30,
             frac=0.15, max_cycle=0.35, gate=0.90,
             drip_weeks=0, reenter_below_sma=False,
             tiers=None, min_dev=None) -> dict:
    """
    mode: "hold"    never sell
          "partial" sell `frac` of the position per signal, max_cycle per cycle
          "full"    sell everything, then start DCA again from zero
    """
    btc = cost = cash = pending = sold_cycle = 0.0
    drip_left = 0
    sells, buys = [], []
    equity = []

    for _, r in slots.iterrows():
        price = float(r.close)

        # ---------------- buy side ----------------
        spend = weekly
        if drip_left > 0 and pending > 0:
            take = pending / drip_left
            spend += take
            pending -= take
            drip_left -= 1
        elif reenter_below_sma and pending > 0 and np.isfinite(r.dev) and r.dev < 0:
            spend += pending
            pending = 0.0
        if spend > 0:
            amt = spend / price * (1 - FEE)
            btc += amt
            cost += spend
            buys.append(price)

        # ---------------- cycle reset ----------------
        if np.isfinite(r.dev) and r.dev < 0:
            sold_cycle = 0.0

        # ---------------- sell side ----------------
        if mode != "hold" and btc > 0 and np.isfinite(r.dev):
            avg = cost / btc if btc else 0.0
            profit = price / avg - 1 if avg else 0.0
            dev_floor = soft_dev if min_dev is None else min_dev
            signal = (
                r.dev > dev_floor and r.rsi > soft_rsi and r.rsi_w > soft_rsi_w
                and profit >= soft_profit
                and (not np.isfinite(r.near_high) or r.near_high >= gate)
            )
            if signal:
                if mode == "full":
                    proceeds = btc * price * (1 - FEE)
                    sells.append(price)
                    cash += proceeds
                    if drip_weeks:
                        pending += proceeds
                        cash -= proceeds
                        drip_left = drip_weeks
                    elif reenter_below_sma:
                        pending += proceeds
                        cash -= proceeds
                    btc = cost = 0.0            # start over
                elif sold_cycle < max_cycle:
                    f = frac
                    if tiers:
                        # deepest tier whose threshold the extension clears
                        f = tiers[0][1]
                        for dev_t, frac_t in tiers:
                            if r.dev >= dev_t:
                                f = frac_t
                    f = min(f, max_cycle - sold_cycle)
                    amt = btc * f
                    proceeds = amt * price * (1 - FEE)
                    btc -= amt
                    cost *= 1 - f
                    cash += proceeds
                    sold_cycle += f
                    sells.append(price)
        equity.append(btc * price + cash + pending)

    final = float(slots["close"].iloc[-1])
    eq = np.array(equity)
    peak = np.maximum.accumulate(eq)
    dd = float(((eq - peak) / np.where(peak > 0, peak, 1)).min())
    closes = slots["close"].to_numpy()
    return {
        "btc": btc, "cash": cash + pending, "value": btc * final + cash + pending,
        "sells": len(sells),
        "vwap_sell": float(np.mean(sells)) if sells else float("nan"),
        "sell_pct": float(np.mean([(closes < p).mean() * 100 for p in sells]))
        if sells else float("nan"),
        "max_dd": dd, "equity": eq,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="BTC_USDT")
    ap.add_argument("--weekly", type=float, default=26.0)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2026-08-01")
    a = ap.parse_args(argv)

    slots = build(a.pair, a.start, a.end)
    contributed = a.weekly * len(slots)
    final = float(slots["close"].iloc[-1])

    variants = [
        ("plain DCA, never sells", dict(mode="hold")),
        ("partial 5%,  cap 35%", dict(mode="partial", frac=0.05)),
        ("partial 10%, cap 35%", dict(mode="partial", frac=0.10)),
        ("partial 15%, cap 35%", dict(mode="partial", frac=0.15)),
        ("partial 25%, cap 35%", dict(mode="partial", frac=0.25)),
        ("partial 15%, cap 20%", dict(mode="partial", frac=0.15, max_cycle=0.20)),
        ("partial 15%, cap 50%", dict(mode="partial", frac=0.15, max_cycle=0.50)),
        ("partial 15%, cap 100%", dict(mode="partial", frac=0.15, max_cycle=1.00)),
        ("tiered 10/20/40 by extension", dict(
            mode="partial", max_cycle=0.50,
            tiers=[(0.20, 0.10), (0.40, 0.20), (0.60, 0.40)])),
        ("tiered 5/15/35 by extension", dict(
            mode="partial", max_cycle=0.50,
            tiers=[(0.20, 0.05), (0.40, 0.15), (0.60, 0.35)])),
        ("mania only (dev>40%), 50%", dict(
            mode="partial", frac=0.50, max_cycle=0.60, min_dev=0.40)),
        ("no cycle-high gate, 15%", dict(mode="partial", frac=0.15, gate=0.0)),
        ("SELL ALL, bank the cash", dict(mode="full")),
        ("SELL ALL, drip back 13w", dict(mode="full", drip_weeks=13)),
        ("SELL ALL, drip back 26w", dict(mode="full", drip_weeks=26)),
        ("SELL ALL, drip back 52w", dict(mode="full", drip_weeks=52)),
        ("SELL ALL, back in under SMA200", dict(mode="full", reenter_below_sma=True)),
        ("SELL ALL, mania only (dev>40%)", dict(
            mode="full", min_dev=0.40, reenter_below_sma=True)),
    ]

    print(f"\n{a.pair}  {a.start}..{a.end}   {len(slots)} weeks   "
          f"contributed {contributed:,.0f}   final price {final:,.0f}")
    print(f"{'variant':<32}{'sells':>6}{'BTC':>9}{'cash':>10}{'value':>10}"
          f"{'vs DCA':>9}{'sell pct':>10}{'max DD':>9}")
    print("-" * 95)
    base = None
    for name, kw in variants:
        r = simulate(slots, a.weekly, **kw)
        if base is None:
            base = r["value"]
        print(f"{name:<32}{r['sells']:>6}{r['btc']:>9.4f}{r['cash']:>10,.0f}"
              f"{r['value']:>10,.0f}{r['value']/base-1:>+8.1%}"
              f"{r['sell_pct']:>9.0f}%{r['max_dd']:>8.1%}")

    print(f"\nvalue at other BTC prices")
    prices = [40_000, final, 90_000, 126_200, 200_000]
    print(f"{'variant':<32}" + "".join(f"{p:>13,}" for p in prices))
    for name, kw in variants:
        r = simulate(slots, a.weekly, **kw)
        cells = "".join(f"{r['btc']*p + r['cash']:>13,.0f}" for p in prices)
        print(f"{name:<32}{cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
