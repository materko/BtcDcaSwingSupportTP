# -*- coding: utf-8 -*-
"""
Trendline fitting shared by the strategies and by scripts/trendlines.py.

A line is anchored on two CONFIRMED swing pivots and extended forward.
Every other confirmed pivot within `tolerance` of it counts as a touch;
lines below `min_touches` are discarded, so only structure the market has
respected repeatedly survives.

No lookahead: a pivot is usable only `right` bars after it forms, a line
is built solely from pivots known at that bar, and it is never refitted
backwards over history it has already been applied to.
"""

from __future__ import annotations

import numpy as np


def confirmed_pivots(values: np.ndarray, left: int, right: int, low: bool):
    """(index, value, bar-it-becomes-known) for every confirmed pivot."""
    n = len(values)
    idx, val, known = [], [], []
    for i in range(left, n - right):
        w = values[i - left : i + right + 1]
        if values[i] == (w.min() if low else w.max()):
            idx.append(i)
            val.append(values[i])
            known.append(i + right)
    return np.array(idx), np.array(val), np.array(known)


def fit_lines(idx, val, known, n_bars, *, tolerance, min_touches,
              lookback, want_support):
    """
    The best trendline in force at each bar.

    Returns (level, slope_pct_per_bar, touches, gradient); level is NaN
    where no line met the touch requirement.
    """
    line_v = np.full(n_bars, np.nan)
    slope_v = np.full(n_bars, np.nan)
    touch_v = np.zeros(n_bars, dtype=int)
    grad_v = np.full(n_bars, np.nan)

    if len(idx) == 0:
        return line_v, slope_v, touch_v, grad_v

    events = sorted(set(known.tolist()))
    for e_pos, bar in enumerate(events):
        avail = np.where(known <= bar)[0]
        if len(avail) < min_touches:
            continue
        avail = avail[-lookback:]
        best = None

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
                # A support line with pivots well below it was broken, not
                # respected; likewise a resistance line with pivots above.
                violated = (
                    bool(np.any(rel < -tolerance * 2)) if want_support
                    else bool(np.any(rel > tolerance * 2))
                )
                if violated or touches < min_touches:
                    continue
                score = (touches, x2)
                if best is None or score > best[0]:
                    best = (score, m, c, touches)

        if best is None:
            continue
        _, m, c, touches = best
        end = events[e_pos + 1] if e_pos + 1 < len(events) else n_bars
        bars = np.arange(bar, end)
        vals = m * bars + c
        line_v[bar:end] = vals
        with np.errstate(divide="ignore", invalid="ignore"):
            slope_v[bar:end] = np.where(vals != 0, m / vals * 100, np.nan)
        touch_v[bar:end] = touches
        grad_v[bar:end] = m

    return line_v, slope_v, touch_v, grad_v
