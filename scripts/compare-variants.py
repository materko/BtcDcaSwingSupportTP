#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare backtest variants against a plain weekly DCA baseline.

Freqtrade's own report is useless for this strategy: it holds ONE
never-closing position, so trade count, win rate and Sharpe-per-trade
say nothing. What matters is how much BTC (and cash) the rules end up
with versus simply buying every Monday.

    python scripts/compare-variants.py user_data/bt/usdt_v0.json ...
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo

FEE = 0.001
VIENNA = ZoneInfo("Europe/Vienna")

PERIODS = [
    ("2019-2020 recovery", "2019-01-01", "2021-01-01"),
    ("2021 cycle top", "2021-01-01", "2022-01-01"),
    ("2022 bear", "2022-01-01", "2023-01-01"),
    ("2023-2025 bull", "2023-01-01", "2025-08-01"),
    ("2025-2026 drawdown", "2025-08-01", "2026-08-01"),
]


def load_prices(pair_slug: str, start: str = "2019-01-01") -> pd.DataFrame:
    p = Path(f"user_data/data/binance/{pair_slug}-1h.feather")
    df = pd.read_feather(p)
    return df[(df["date"] >= start) & (df["date"] < "2026-08-01")].reset_index(drop=True)


def price_at(px: pd.DataFrame, when: str) -> float:
    idx = pd.DatetimeIndex(px["date"]).searchsorted(pd.Timestamp(when, tz="UTC"))
    idx = min(idx, len(px) - 1)
    return float(px["close"].iloc[idx])


def baseline(px: pd.DataFrame, weekly: float) -> pd.DataFrame:
    """Plain DCA: buy `weekly` every Monday 10:00 Vienna."""
    d = px.copy()
    loc = d["date"].dt.tz_convert(VIENNA)
    d["wd"], d["hr"] = loc.dt.weekday, loc.dt.hour
    iso = loc.dt.isocalendar()
    d["wk"] = iso.year * 100 + iso.week
    slot = d[(d["wd"] == 0) & (d["hr"] == 10)].drop_duplicates("wk").copy()
    slot["btc"] = weekly / slot["close"] * (1 - FEE)
    slot["cum_btc"] = slot["btc"].cumsum()
    slot["cum_spent"] = weekly * np.arange(1, len(slot) + 1)
    return slot[["date", "close", "cum_btc", "cum_spent"]]


def calendar_seller(px: pd.DataFrame, weekly: float, every: int,
                    frac: float, recycle: float = 0.0) -> dict:
    """
    Weekly DCA that sells `frac` of the holding every `every` weeks,
    price-blind, recycling `recycle` of the proceeds into the next buy.

    This is the benchmark that actually matters. Plain DCA never sells at
    all, so comparing total value against it only says something at one
    particular price. A price-blind seller gives up the same exposure as
    the strategy does, which isolates whether the SIGNAL is worth
    anything.
    """
    d = px.copy()
    loc = d["date"].dt.tz_convert(VIENNA)
    iso = loc.dt.isocalendar()
    d["wk"] = iso.year * 100 + iso.week
    slots = d[(loc.dt.weekday == 0) & (loc.dt.hour == 10)].drop_duplicates("wk")
    slots = slots.reset_index(drop=True)
    closes = px["close"].to_numpy()
    final = float(closes[-1])

    btc = cash = pot = 0.0
    bq = bb = sq = sb = 0.0
    sells = []
    for i, r in slots.iterrows():
        spend = weekly + pot
        pot = 0.0
        amt = spend / r.close * (1 - FEE)
        btc += amt
        bq += spend
        bb += amt
        if every and i > 0 and i % every == 0 and btc > 0:
            s = btc * frac
            proceeds = s * r.close * (1 - FEE)
            btc -= s
            sq += proceeds
            sb += s
            pot += proceeds * recycle
            cash += proceeds * (1 - recycle)
            sells.append(r.close)
    return {
        "btc": btc, "cash": cash + pot, "value": btc * final + cash + pot,
        "sells": len(sells), "vwap_buy": bq / bb,
        "vwap_sell": (sq / sb) if sb else float("nan"),
        "sell_pct": float(np.mean([(closes < p).mean() * 100 for p in sells]))
        if sells else float("nan"),
    }


def match_calendar(px: pd.DataFrame, weekly: float, every: int,
                   target_btc: float, recycle: float = 0.0) -> dict:
    """Bisect the sold fraction so the calendar seller ends with
    `target_btc`, i.e. it gives up exactly as much BTC as the strategy."""
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = (lo + hi) / 2
        if calendar_seller(px, weekly, every, mid, recycle)["btc"] > target_btc:
            lo = mid
        else:
            hi = mid
    out = calendar_seller(px, weekly, every, (lo + hi) / 2, recycle)
    out["frac"] = (lo + hi) / 2
    return out


def orders_of(path: Path) -> pd.DataFrame:
    """Read the trade orders straight out of the exported zip.

    Freqtrade names the JSON inside the archive after the ORIGINAL export,
    so renaming the zip breaks its own loader - read it by content instead.
    """
    with zipfile.ZipFile(path) as z:
        names = [
            n for n in z.namelist()
            if n.endswith(".json") and "market_change" not in n and "meta" not in n
        ]
        if not names:
            raise ValueError(f"no result json inside {path}")
        stats = json.loads(z.read(names[0]).decode("utf-8"))

    strat = next(iter(stats["strategy"].values()))
    tr = strat["trades"][0]
    rows = []
    for o in tr["orders"]:
        tag = o.get("ft_order_tag") or "?"
        base = tag.rsplit("_", 1)[0] if tag[-1].isdigit() else tag
        if base == "force_exit":  # freqtrade's synthetic final liquidation
            continue
        rows.append(
            {
                "date": pd.to_datetime(o["order_filled_timestamp"], unit="ms", utc=True),
                "tag": base,
                "side": o["ft_order_side"],
                "amount": o["amount"],
                "price": o["safe_price"],
                "cost": o["cost"],
            }
        )
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def state_at(d: pd.DataFrame, when: pd.Timestamp,
             wallet: float = 0.0) -> tuple[float, float]:
    """(BTC held, cash position) as of `when`.

    BUG FIXED: this used to return the gross sell proceeds as "cash",
    never deducting what the buys cost. Any strategy that recycles
    proceeds into new buys therefore had the same money counted again on
    every lap, and the error grew with churn - up to +76% on the most
    active variant. Cash is now proper double entry:

        cash = wallet - everything spent + everything received

    Checked against Freqtrade's own final balance: agrees to within
    rounding on every run tested.
    """
    s = d[d["date"] <= when]
    buys, sells = s[s.side == "buy"], s[s.side == "sell"]
    btc = buys["amount"].sum() * (1 - FEE) - sells["amount"].sum()
    cash = wallet - buys["cost"].sum() + (sells["cost"] * (1 - FEE)).sum()
    return float(btc), float(cash)


def summarise(name: str, d: pd.DataFrame, px: pd.DataFrame, base: pd.DataFrame,
              weekly: float, wallet: float = 0.0) -> dict:
    closes = px["close"].to_numpy()
    final = closes[-1]
    end = pd.Timestamp("2026-08-01", tz="UTC")

    btc, cash = state_at(d, end, wallet)
    value = btc * final + cash
    contributed = float(base["cum_spent"].iloc[-1])
    b_btc = float(base["cum_btc"].iloc[-1])
    b_value = b_btc * final + (wallet - float(base["cum_spent"].iloc[-1]))

    sells = d[d.side == "sell"]
    if len(sells):
        vwap_sell = (sells.price * sells.amount).sum() / sells.amount.sum()
        pct = np.mean([(closes < p).mean() * 100 for p in sells.price])
    else:
        vwap_sell, pct = float("nan"), float("nan")
    buys = d[d.side == "buy"]
    vwap_buy = (buys.price * buys.amount).sum() / buys.amount.sum()

    return {
        "name": name,
        "orders": len(d),
        "sells": len(sells),
        "btc": btc,
        "cash": cash,
        "value": value,
        "contributed": contributed,
        "vs_base_btc": btc / b_btc - 1 if b_btc else float("nan"),
        "vs_base_value": value / b_value - 1 if b_value else float("nan"),
        "vwap_buy": vwap_buy,
        "vwap_sell": vwap_sell,
        "sell_pct": pct,
        "tags": collections.Counter(d["tag"]),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("exports", nargs="+", help="exported backtest json/zip files")
    ap.add_argument("--pair-slug", default="BTC_USDT")
    ap.add_argument("--weekly", type=float, default=26.0)
    ap.add_argument("--periods", action="store_true", help="also break down by period")
    ap.add_argument("--start", default="2019-01-01", help="first tradeable date")
    ap.add_argument("--calendar", action="store_true",
                    help="add price-blind calendar sellers matched on final BTC")
    ap.add_argument("--wallet", type=float, default=12000.0,
                    help="dry_run_wallet the backtest started from")
    a = ap.parse_args(argv)

    px = load_prices(a.pair_slug, a.start)
    base = baseline(px, a.weekly)
    final = float(px["close"].iloc[-1])

    results = []
    for f in a.exports:
        p = Path(f)
        if not p.exists():
            cand = sorted(p.parent.glob(p.stem + "*.zip"))
            if not cand:
                print(f"skip {f}: not found", file=sys.stderr)
                continue
            p = cand[-1]
        results.append(summarise(p.stem, orders_of(p), px, base, a.weekly, a.wallet))

    b_btc = float(base["cum_btc"].iloc[-1])
    contributed = float(base["cum_spent"].iloc[-1])
    b_cash = a.wallet - contributed
    print(f"\n{a.pair_slug}   contributed {contributed:,.0f}   final price {final:,.0f}")
    print(f"{'variant':<22}{'orders':>7}{'sells':>6}{'BTC':>10}{'cash':>10}"
          f"{'value':>10}{'vs DCA btc':>12}{'vs DCA val':>12}{'sell pct':>10}")
    print("-" * 99)
    print(f"{'plain weekly DCA':<22}{len(base):>7}{0:>6}{b_btc:>10.4f}{b_cash:>10,.0f}"
          f"{b_btc*final + b_cash:>10,.0f}{'-':>12}{'-':>12}{'-':>10}")
    for r in results:
        print(f"{r['name']:<22}{r['orders']:>7}{r['sells']:>6}{r['btc']:>10.4f}"
              f"{r['cash']:>10,.0f}{r['value']:>10,.0f}"
              f"{r['vs_base_btc']:>+11.1%}{r['vs_base_value']:>+12.1%}"
              f"{r['sell_pct']:>9.0f}%")

    # NOTE: the calendar sellers below are funded by EXTERNAL weekly
    # contributions and start from zero cash, while the strategy rows are
    # funded from `--wallet`. Their sell VWAP and sell percentile are
    # directly comparable (both are price averages); their cash and value
    # columns are NOT on the same basis as the strategy rows.
    if a.calendar and results:
        target = results[0]["btc"]
        print()
        print("PRICE-BLIND CALENDAR SELLERS, matched to end with the same BTC "
              f"({target:.4f})")
        print(f"  {'variant':<32}{'sells':>6}{'sell VWAP':>11}{'sell pct':>10}"
              f"{'cash':>10}{'value':>10}")
        for every, lab in ((13, "quarterly"), (26, "semi-annual")):
            for rec, rl in ((0.0, "hold cash"), (0.5, "recycle 50%")):
                c = match_calendar(px, a.weekly, every, target, rec)
                print(f"  {lab + ', ' + rl:<32}{c['sells']:>6}{c['vwap_sell']:>11,.0f}"
                      f"{c['sell_pct']:>9.0f}%{c['cash']:>10,.0f}{c['value']:>10,.0f}")
        for r in results:
            print(f"  {r['name'][:30]:<32}{r['sells']:>6}{r['vwap_sell']:>11,.0f}"
                  f"{r['sell_pct']:>9.0f}%{r['cash']:>10,.0f}{r['value']:>10,.0f}")

    if a.periods:
        for r_i, f in enumerate(a.exports):
            p = Path(f)
            if not p.exists():
                cand = sorted(p.parent.glob(p.stem + "*.zip"))
                if not cand:
                    continue
                p = cand[-1]
            d = orders_of(p)
            print(f"\nPERIOD BREAKDOWN - {p.stem}")
            print(f"  {'period':<22}{'buys':>6}{'sells':>6}{'BTC held':>10}"
                  f"{'cash':>10}{'value':>10}{'DCA value':>11}{'edge':>9}")
            for label, s, e in PERIODS:
                ts = pd.Timestamp(e, tz="UTC")
                win = d[(d.date >= pd.Timestamp(s, tz="UTC")) & (d.date < ts)]
                btc, cash = state_at(d, ts, a.wallet)
                pr = price_at(px, e)
                val = btc * pr + cash
                bb = base[base.date < ts]["cum_btc"]
                bval = (float(bb.iloc[-1]) if len(bb) else 0.0) * pr
                edge = val / bval - 1 if bval else float("nan")
                print(f"  {label:<22}{(win.side=='buy').sum():>6}"
                      f"{(win.side=='sell').sum():>6}{btc:>10.4f}{cash:>10,.0f}"
                      f"{val:>10,.0f}{bval:>11,.0f}{edge:>+8.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
