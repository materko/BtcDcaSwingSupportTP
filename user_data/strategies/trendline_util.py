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


def confirmed_breaks(close, low, high, line, buffer, want_support):
    """
    Break-and-retest confirmation, not a bare break.

    A single close through a trendline is noise: price dips under, the
    line gets redrawn, the move continues. Measured on BTC/USDT, bare
    breaks were followed by a HIGHER price thirty days later in 56% of
    cases. Three steps are required instead:

      1. price closes through the line
      2. it runs to an extreme, then comes back TO the line
      3. it then takes out that extreme

    Only step 3 emits the signal. The extreme in step 2 is the level the
    move turned back from, so taking it out is the market refusing the
    retest - that is the confirmation.

    A recovery well back through the line at any point cancels the setup.

    Returns an int array, 1 on the bar the break is confirmed.
    """
    n = len(close)
    out = np.zeros(n, dtype=int)
    state = 0          # 0 idle, 1 broken and tracking the extreme, 2 retested
    extreme = np.nan

    for i in range(n):
        lvl = line[i]
        if not np.isfinite(lvl):
            state, extreme = 0, np.nan
            continue

        c = close[i]
        through = c < lvl * (1 - buffer) if want_support else c > lvl * (1 + buffer)
        back = c >= lvl if want_support else c <= lvl
        recovered = (
            c > lvl * (1 + buffer * 2) if want_support
            else c < lvl * (1 - buffer * 2)
        )

        if state == 0:
            if through:
                state = 1
                extreme = low[i] if want_support else high[i]
        elif state == 1:
            extreme = (
                min(extreme, low[i]) if want_support else max(extreme, high[i])
            )
            if back:
                state = 2
        elif state == 2:
            took_out = c < extreme if want_support else c > extreme
            if took_out:
                out[i] = 1
                state, extreme = 0, np.nan
            elif recovered:
                state, extreme = 0, np.nan

    return out


def line_touches(low, high, close, line, tolerance, buffer, want_support):
    """
    A touch that HOLDS: the wick reaches the line and the close respects
    it. This is the line acting as support or resistance rather than
    breaking, and it is the signal to buy (support) or sell (resistance).
    """
    if line is None:
        return np.zeros(len(close), dtype=int)
    valid = np.isfinite(line)
    if want_support:
        reached = low <= line * (1 + tolerance)
        held = close >= line * (1 - buffer)
    else:
        reached = high >= line * (1 - tolerance)
        held = close <= line * (1 + buffer)
    return (valid & reached & held).astype(int)
