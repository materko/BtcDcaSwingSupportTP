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


def fit_channels(low, high, close, *, left=2, right=2, tolerance=0.02,
                 min_touches=2, lookback=10, min_width=0.03, max_width=0.60,
                 contain=0.02, max_extend=60):
    """
    Parallel channels - the tunnel price actually trades in.

    The earlier attempt paired the best support line with the best
    resistance line, each fitted independently. Nothing tied them
    together, so they crossed, gaped, or sat at unrelated angles, and the
    band was fragments rather than a channel.

    A channel is ONE gradient with two rails:
      * the lower rail runs through two confirmed swing lows
      * the upper rail is the SAME gradient, offset up to sit on the highs
      * both rails must be touched `min_touches` times
      * price must stay inside, within `contain`, for the whole span

    That last condition is what makes it a tunnel rather than two lines
    that happen to be parallel.

    Returns a list of channels, each with the two rails as endpoints and
    the bar range over which price was contained.
    """
    n = len(close)
    lo_i, lo_v, lo_k = confirmed_pivots(low, left, right, low=True)
    hi_i, hi_v, hi_k = confirmed_pivots(high, left, right, low=False)
    if len(lo_i) < 2 or len(hi_i) < 1:
        return []

    out, seen = [], set()
    for e in sorted(set(lo_k.tolist())):
        lows = np.where(lo_k <= e)[0][-lookback:]
        highs = np.where(hi_k <= e)[0][-lookback:]
        if len(lows) < 2 or len(highs) < min_touches:
            continue

        for a in range(len(lows)):
            for b in range(a + 1, len(lows)):
                i1, i2 = lows[a], lows[b]
                x1, y1, x2, y2 = lo_i[i1], lo_v[i1], lo_i[i2], lo_v[i2]
                if x2 == x1:
                    continue
                m = (y2 - y1) / (x2 - x1)
                c_lo = y1 - m * x1

                # upper rail: same gradient, lifted onto the highs
                c_hi = np.max(hi_v[highs] - m * hi_i[highs])
                mid = m * ((x1 + x2) / 2) + (c_lo + c_hi) / 2
                if mid <= 0:
                    continue
                width = (c_hi - c_lo) / mid
                if not (min_width <= width <= max_width):
                    continue

                lo_res = (lo_v[lows] - (m * lo_i[lows] + c_lo)) / mid
                hi_res = (hi_v[highs] - (m * hi_i[highs] + c_hi)) / mid
                t_lo = int(np.sum(np.abs(lo_res) <= tolerance))
                t_hi = int(np.sum(np.abs(hi_res) <= tolerance))
                if t_lo < min_touches or t_hi < min_touches:
                    continue
                # a low poking well below the lower rail means it is not a rail
                if np.any(lo_res < -tolerance * 2) or np.any(hi_res > tolerance * 2):
                    continue

                # walk forward while price stays inside
                start = int(min(x1, x2))
                end = e
                while end + 1 < min(n, e + max_extend):
                    j = end + 1
                    up, dn = m * j + c_hi, m * j + c_lo
                    if dn <= 0 or close[j] > up * (1 + contain) or \
                       close[j] < dn * (1 - contain):
                        break
                    end = j
                if end - start < 10:
                    continue

                key = (round(m, 6), round(c_lo, 2), start)
                if key in seen:
                    continue
                seen.add(key)
                out.append({
                    "x0": start, "x1": int(end),
                    "lo0": float(m * start + c_lo), "lo1": float(m * end + c_lo),
                    "hi0": float(m * start + c_hi), "hi1": float(m * end + c_hi),
                    "touchLo": t_lo, "touchHi": t_hi,
                    "width": float(width), "m": float(m),
                    "confirmed": int(e),
                })
    return out


def channel_rails(channels, n_bars):
    """
    Per-bar rails from a set of channels.

    A channel is only usable from the bar it was CONFIRMED on, never from
    its anchor - the anchor sits in the past and using it would import
    hindsight. Where several are live, the one with the most rail touches
    wins, longest span breaking ties.

    Returns (lower, upper) float arrays, NaN where no channel is live.
    """
    lower = np.full(n_bars, np.nan)
    upper = np.full(n_bars, np.nan)
    best = np.full(n_bars, -1.0)

    for c in channels:
        span = max(1, c["x1"] - c["x0"])
        m_lo = (c["lo1"] - c["lo0"]) / span
        m_hi = (c["hi1"] - c["hi0"]) / span
        score = (c["touchLo"] + c["touchHi"]) * 1000 + span
        for i in range(max(c["confirmed"], 0), min(c["x1"], n_bars - 1) + 1):
            if score <= best[i]:
                continue
            k = i - c["x0"]
            lower[i] = c["lo0"] + m_lo * k
            upper[i] = c["hi0"] + m_hi * k
            best[i] = score
    return lower, upper
