#!/usr/bin/env python3
"""NSE Time Machine (nse-timemachine): trader-timemachine rebuilt for the Indian market.

The same way of thinking as the original (github.com/Jakeschincariol/day-trader-skill,
MIT): replay the rest of the session 10,000 times, each 5-minute bar drawn whole from the
stock's own bars at the same time of day (+-2 bars) over its last 60 full sessions, check
the stop before the target in every bar, and re-run the same rule on every real past
session. Only the market changed, and things were added around that core:

  * NSE session: 9:15 AM to 3:30 PM IST, 75 five-minute bars, no daylight saving,
    NSE tick sizes (0.01 / 0.05 / 0.10 / 1 / 5) for stops.
  * Two-sided reading: the same 10,000 replays checked for a buy and a sell bracket at once
    -> BUY / NEUTRAL / SELL potentials.
  * Next-session mode: after the close (or before the open) it replays the whole next
    session, the opening bar drawn from the stock's own real overnight gaps.
  * Fast engine: NumPy, vectorised (10,000 replays in tens of milliseconds). --exact runs
    the original's pure-Python random.Random draws instead (identical algorithm; with US
    session settings it reproduces the original reel to the last digit, see tests).
  * Pattern archetypes: the replays grouped into 5 typical future shapes with odds.
  * Swing mode on daily bars, a reliability backtest of the odds, the ORB plan for today,
    and a whole-Nifty-50 scan.

    python3 nse_timemachine.py now RELIANCE                 # BUY / NEUTRAL / SELL potentials
    python3 nse_timemachine.py now RELIANCE --entry 1324.9  # e.g. the live price from TradingView
    python3 nse_timemachine.py scan                         # all Nifty 50, ranked
    python3 nse_timemachine.py orb TCS                      # today's opening-range breakout plan + odds
    python3 nse_timemachine.py run --symbol RELIANCE --date 2026-12-09 --entry 1324.9 \\
        --stop 1318.2 --target 1331.6 --entry-time "10:15 AM"   # the original plan mode
    python3 nse_timemachine.py swing INFY --days 5          # daily bars, next 5 sessions
    python3 nse_timemachine.py backtest HDFCBANK            # how honest were the odds?
    python3 nse_timemachine.py chart RELIANCE               # ASCII fan chart

A simulation built from the stock's own recent bars is not a prediction: results, news,
policy and big moves can do what the last 60 sessions never did. Education and tooling,
not investment advice.
"""

import argparse
import datetime
import json
import math
import os
import random
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import nse_data  # noqa: E402

try:
    import numpy as np
except Exception:   # the exact engine needs nothing but Python
    np = None

VERSION = nse_data.VERSION
INTERVAL = 300
MIN_SESSIONS = 20
SAMPLE_PATHS = 160
BAND_PATHS = 2000
BAND_Q = (0.05, 0.25, 0.5, 0.75, 0.95)
HIST_BINS = 24
COIN_FLIP = 0.05     # verdict thresholds, the original's
STRONG = 0.15
MANY_NEITHER = 0.40
EPOCH = datetime.datetime(1970, 1, 1)
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
SPARK = "▁▂▃▄▅▆▇█"


class TMError(Exception):
    pass


# ---------------------------------------------------------------- markets

def _nth_sunday(year, month, n):
    d = datetime.date(year, month, 1)
    d += datetime.timedelta(days=(6 - d.weekday()) % 7)
    return d + datetime.timedelta(weeks=n - 1)


def eastern_offset(utc):
    y = utc.year
    start = datetime.datetime.combine(_nth_sunday(y, 3, 2), datetime.time(7, 0))
    end = datetime.datetime.combine(_nth_sunday(y, 11, 1), datetime.time(6, 0))
    naive = utc.replace(tzinfo=None)
    return -4 if start <= naive < end else -5


class Market(object):
    """A regular session on a 5-minute grid. NSE is the product; US only exists so the tests can
    replay the original trader-timemachine reel through this engine and match it digit for digit."""

    def __init__(self, name, open_min, bars, offset, tick, tz, early=None, early_min=None):
        self.name, self.open_min, self.bars, self._offset = name, open_min, bars, offset
        self.tick, self.tz, self.early, self.early_min = tick, tz, early or {}, early_min
        self.close_min = open_min + 5 * bars

    def offset_hours(self, utc):
        return self._offset(utc) if callable(self._offset) else self._offset

    def to_local(self, utc):
        return utc.replace(tzinfo=None) + datetime.timedelta(hours=self.offset_hours(utc))

    def to_utc(self, local):
        if not callable(self._offset):
            return local - datetime.timedelta(hours=self._offset)
        for off in (-4, -5):
            utc = local - datetime.timedelta(hours=off)
            if self._offset(utc) == off:
                return utc
        return local + datetime.timedelta(hours=5)

    def end_min(self, date):
        return self.early_min if date in self.early else self.close_min


NSE = Market("NSE", 9 * 60 + 15, 75, 5.5, 0.05, "IST")
US = Market("US", 9 * 60 + 30, 78, eastern_offset, 0.01, "ET",
            early={"2026-11-27": "day after Thanksgiving", "2026-12-24": "Christmas Eve",
                   "2027-11-26": "day after Thanksgiving"}, early_min=13 * 60)


# ---------------------------------------------------------------- time

def utc_of(ts):
    return EPOCH + datetime.timedelta(seconds=int(ts))


def parse_now(text, market=NSE):
    """ISO time -> naive UTC. A time without an offset is the market's local time (IST for NSE)."""
    if not text:
        return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0, tzinfo=None)
    t = str(text).strip().replace("Z", "+00:00")
    try:
        dt = datetime.datetime.fromisoformat(t)
    except ValueError:
        raise TMError("--now wants a time like \"2026-12-09 10:15\" (%s) or ...Z (UTC)" % market.tz)
    if dt.tzinfo is None:
        return market.to_utc(dt)
    return (dt - dt.utcoffset()).replace(tzinfo=None)


def parse_clock(text, what, market=NSE):
    """'10:15 AM', '10:15am', '15:15' or '3:15' (a bare 1 to 8 o'clock means p.m.) -> minutes."""
    m = re.match(r"^\s*(\d{1,2}):(\d{2})\s*(?:([AaPp])\.?\s*[Mm]\.?)?\s*$", str(text or ""))
    if not m:
        raise TMError("%s wants a %s time like 10:15 AM or 15:15, not %r" % (what, market.tz, text))
    h, mi, ap = int(m.group(1)), int(m.group(2)), (m.group(3) or "").lower()
    if mi > 59 or h > 23 or (ap and not 1 <= h <= 12):
        raise TMError("%s %r is not a clock time" % (what, text))
    if ap == "p" and h != 12:
        h += 12
    elif ap == "a" and h == 12:
        h = 0
    elif not ap and 1 <= h <= 8:
        h += 12
    return h * 60 + mi


def clock12(minutes):
    h, m = divmod(int(minutes), 60)
    return "%d:%02d %s" % (h % 12 or 12, m, "AM" if h < 12 else "PM")


def clock24(minutes):
    return "%02d:%02d" % divmod(int(minutes), 60)


def rupees(x, tick=0.05):
    if x is None:
        return "-"
    dec = 2 if tick < 1 else 0
    return "₹{:,.{d}f}".format(x, d=dec)


def money(x, cur="₹"):
    return "%s%s" % (cur, "{:,.2f}".format(x))


# ---------------------------------------------------------------- bars and sessions

def parse_bars(rows, now_utc, market=NSE, data_time=None):
    """Bars (ts, o, h, l, c, v) -> (bars, dropped): regular-session 5-minute bars only, oldest first.
    Dropped: a missing price, off the 5-minute grid (a live tick), not complete yet (now < start + 5 min,
    now being the earlier of the clock and the data's own time), or outside the session (NSE's
    3:30/3:35 PM closing-print rows, pre-open)."""
    as_of = now_utc
    if data_time is not None and utc_of(data_time) < as_of:
        as_of = utc_of(data_time)
    dropped = {"no_price": 0, "off_grid": 0, "not_complete": 0, "outside_hours": 0}
    out = {}
    if not callable(market._offset):          # fixed offset (IST): plain integer arithmetic, ~10x faster
        off = int(round(market._offset * 3600))
        as_of_ts = (as_of - EPOCH).total_seconds()
        span = market.bars * 5
        dates = {}
        for row in rows:
            ts, o, h, l, c = row[0], row[1], row[2], row[3], row[4]
            if ts is None or None in (o, h, l, c):
                dropped["no_price"] += 1
                continue
            ts = int(ts)
            if ts % INTERVAL:
                dropped["off_grid"] += 1
                continue
            dn, sec = divmod(ts + off, 86400)
            mod = sec // 60
            mins = mod - market.open_min
            if mins < 0 or mins >= span:
                dropped["outside_hours"] += 1
                continue
            if ts + INTERVAL > as_of_ts:
                dropped["not_complete"] += 1
                continue
            ds = dates.get(dn)
            if ds is None:
                ds = dates[dn] = (datetime.date(1970, 1, 1) + datetime.timedelta(days=dn)).isoformat()
            out[ts] = {"ts": ts, "date": ds, "slot": mins // 5, "start": "%02d:%02d" % divmod(mod, 60),
                       "o": o, "h": h, "l": l, "c": c, "v": (row[5] if len(row) > 5 else 0) or 0}
        return [out[t] for t in sorted(out)], dropped
    for row in rows:
        ts, o, h, l, c = row[0], row[1], row[2], row[3], row[4]
        v = row[5] if len(row) > 5 else 0
        if ts is None or None in (o, h, l, c):
            dropped["no_price"] += 1
            continue
        ts = int(ts)
        if ts % INTERVAL:
            dropped["off_grid"] += 1
            continue
        start = utc_of(ts)
        local = market.to_local(start)
        mins = local.hour * 60 + local.minute - market.open_min
        if mins < 0 or mins >= market.bars * 5:
            dropped["outside_hours"] += 1
            continue
        if start + datetime.timedelta(seconds=INTERVAL) > as_of:
            dropped["not_complete"] += 1
            continue
        out[ts] = {"ts": ts, "date": local.date().isoformat(), "slot": mins // 5, "start": local.strftime("%H:%M"),
                   "o": o, "h": h, "l": l, "c": c, "v": v or 0}
    return [out[t] for t in sorted(out)], dropped


def split_sessions(bars):
    days = {}
    for b in bars:
        days.setdefault(b["date"], {})[b["slot"]] = b
    return days


def full_sessions(days, before, nbars, until_date_inclusive=False):
    """Full sessions (every bar) before `before` (or up to it, inclusive), oldest first, and the short
    ones left out (half days, special sessions such as Muhurat trading, gaps in the data)."""
    full, short = [], []
    for d in sorted(days):
        if d > before or (d == before and not until_date_inclusive):
            continue
        s = days[d]
        if len(s) == nbars:
            full.append((d, [s[i] for i in range(nbars)]))
        else:
            short.append({"date": d, "bars": len(s)})
    return full, short


# ---------------------------------------------------------------- the pool (the original's sim.py)

def build_pool(sessions, nbars):
    """pool[i] = every past session's bar i as (o, h, l, c) / bar i-1's close, in date order."""
    pool = [[] for _ in range(nbars)]
    for _, D in sessions:
        for i in range(1, nbars):
            pc = D[i - 1]["c"]
            pool[i].append((D[i]["o"] / pc, D[i]["h"] / pc, D[i]["l"] / pc, D[i]["c"] / pc))
    return pool


def build_gap_pool(sessions, days, nbars):
    """The opening bar of each pool session against the previous session's last close: the stock's
    own real overnight gaps (NSE has no pre-market trading to smooth them)."""
    order = sorted(days)
    prev_of = {d: order[i - 1] for i, d in enumerate(order) if i}
    gaps = []
    for d, D in sessions:
        p = prev_of.get(d)
        if p is None or (nbars - 1) not in days[p]:
            continue
        pc = days[p][nbars - 1]["c"]
        b = D[0]
        gaps.append((b["o"] / pc, b["h"] / pc, b["l"] / pc, b["c"] / pc))
    return gaps


def pct(a, q):
    return a[min(len(a) - 1, int(q * len(a)))]


# ---------------------------------------------------------------- engines

class Sim(object):
    """What both engines hand back: final closes, plan outcomes, bands, sample paths, and (fast only)
    the whole close matrix for the pattern archetypes."""
    pass


def simulate_exact(pool, k, last, entry, plans, replays=10000, seed=19, window=2, nbars=75, gap=None,
                   keep_paths=SAMPLE_PATHS):
    """The original algorithm, draw for draw: random.Random(seed); for each bar a slot
    i + randint(-window, window) kept in 1..nbars-1, then random.choice of a past bar there.
    plans: [(side, stop, target), ...] all checked on the same replays, stop before target in a bar.
    k = -1 means the next session: bar 0 is drawn from the gap pool (no window)."""
    def slot(rng, i):
        return i if window == 0 else min(nbars - 1, max(1, i + rng.randint(-window, window)))

    if k < 0 and not gap:
        raise TMError("no overnight gaps in the data to start a next-session replay")
    rng = random.Random(seed)
    choice = rng.choice
    P = len(plans)
    longs = [p[0] == "buy" for p in plans]
    stops = [p[1] for p in plans]
    targets = [p[2] for p in plans]
    outcomes = [[None] * replays for _ in range(P)]
    first_bar = [[-1] * replays for _ in range(P)]
    closes = [0.0] * replays
    keep = max(keep_paths, 0)
    band_n = min(BAND_PATHS, replays)
    paths, band_paths = [], []
    for n in range(replays):
        p = entry
        oc = [None] * P
        path = [entry] if n < keep else None
        bpath = [entry] if n < band_n else None
        j = 0
        for i in range(k + 1, last + 1):
            if i == 0:
                o, h, l, c = choice(gap)
            else:
                o, h, l, c = choice(pool[slot(rng, i)])
            hi, lo, cl = p * h, p * l, p * c
            for q in range(P):
                if oc[q] is None:
                    if longs[q]:
                        if lo <= stops[q]:
                            oc[q] = "stop"        # both inside one bar: count the loss (conservative)
                        elif hi >= targets[q]:
                            oc[q] = "target"
                    else:
                        if hi >= stops[q]:
                            oc[q] = "stop"
                        elif lo <= targets[q]:
                            oc[q] = "target"
                    if oc[q] is not None:
                        first_bar[q][n] = j
            p = cl
            j += 1
            if path is not None:
                path.append(round(p, 2))
            if bpath is not None:
                bpath.append(p)
        for q in range(P):
            outcomes[q][n] = oc[q] or "close"
        closes[n] = p
        if path is not None:
            paths.append(path)
        if bpath is not None:
            band_paths.append(bpath)
    s = Sim()
    s.engine, s.closes, s.outcomes, s.first_bar = "exact", closes, outcomes, first_bar
    s.sample_paths = paths[:SAMPLE_PATHS]
    s.kept_paths = paths
    s.bands = []
    for jj in range(last - k + 1):
        col = sorted(pp[jj] for pp in band_paths)
        s.bands.append([round(pct(col, qq), 2) for qq in BAND_Q])
    s.band_paths = len(band_paths)
    s.matrix = None
    return s


class PoolArrays(object):
    def __init__(self, pool, gap, nbars):
        n = len(pool[1]) if nbars > 1 else 0
        self.n, self.nbars = n, nbars
        A = np.ones((4, nbars, max(n, 1)))
        for i in range(1, nbars):
            if pool[i]:
                A[:, i, :] = np.asarray(pool[i], dtype=float).T
        self.O, self.H, self.L, self.C = A[0], A[1], A[2], A[3]
        self.gap = np.asarray(gap, dtype=float) if gap else None


def simulate_fast(PA, k, last, entry, plans, replays=10000, seed=19, window=2):
    """The same replays, vectorised with NumPy: draws for every replay and bar at once, then the
    first bar that touches a stop or a target, stop first inside a bar (the original's rule)."""
    nbars = PA.nbars
    rng = np.random.default_rng(seed)
    idx = np.arange(k + 1, last + 1)
    nb = len(idx)
    if window:
        J = idx[None, :] + rng.integers(-window, window + 1, size=(replays, nb))
        np.clip(J, 1, nbars - 1, out=J)
    else:
        J = np.broadcast_to(np.clip(idx, 1, nbars - 1), (replays, nb)).copy()
    S = rng.integers(0, PA.n, size=(replays, nb))
    flat = J * PA.n + S
    H = np.take(PA.H.ravel(), flat)
    L = np.take(PA.L.ravel(), flat)
    C = np.take(PA.C.ravel(), flat)
    if k < 0:
        if PA.gap is None or not len(PA.gap):
            raise TMError("no overnight gaps in the data to start a next-session replay")
        g = rng.integers(0, len(PA.gap), size=replays)
        H[:, 0], L[:, 0], C[:, 0] = PA.gap[g, 1], PA.gap[g, 2], PA.gap[g, 3]
    closes = entry * np.cumprod(C, axis=1)
    prev = np.empty_like(closes)
    prev[:, 0] = entry
    prev[:, 1:] = closes[:, :-1]
    highs, lows = prev * H, prev * L
    rows = np.arange(replays)
    outcomes, first_bar = [], []
    for side, stop, target in plans:
        if side == "buy":
            hs, ht = lows <= stop, highs >= target
        else:
            hs, ht = highs >= stop, lows <= target
        anyh = hs | ht
        has = anyh.any(axis=1)
        first = anyh.argmax(axis=1)
        st = hs[rows, first]
        code = np.where(has, np.where(st, 2, 1), 0)       # 0 close, 1 target, 2 stop
        outcomes.append(code)
        first_bar.append(np.where(has, first, -1))
    s = Sim()
    s.engine, s.closes, s.outcomes, s.first_bar = "fast", closes[:, -1], outcomes, first_bar
    full = np.concatenate([np.full((replays, 1), entry), closes], axis=1)
    s.matrix = full
    s.sample_paths = np.round(full[:SAMPLE_PATHS], 2).tolist()
    s.kept_paths = None
    srt = np.sort(full, axis=0)
    s.bands = []
    for j in range(full.shape[1]):
        col = srt[:, j]
        s.bands.append([round(float(col[min(replays - 1, int(q * replays))]), 2) for q in BAND_Q])
    s.band_paths = replays
    return s


def _codes(sim, q):
    """Plan q's outcomes as 'target' / 'stop' / 'close' strings, from either engine."""
    o = sim.outcomes[q]
    if sim.engine == "fast":
        names = np.array(["close", "target", "stop"])
        return names[o].tolist()
    return o


def plan_stats(sim, q, entry, stop, target, side, replays):
    """The original's numbers for one plan: odds, green, average R."""
    long = side == "buy"
    risk = (entry - stop) if long else (stop - entry)
    r_target = round(((target - entry) if long else (entry - target)) / risk, 4)
    if sim.engine == "fast":
        code = sim.outcomes[q]
        closes = sim.closes
        n_t, n_s = int((code == 1).sum()), int((code == 2).sum())
        n_c = replays - n_t - n_s
        up = closes > entry if long else closes < entry
        green = int(((code == 1) | ((code == 0) & up)).sum())
        R = np.where(code == 1, r_target, np.where(code == 2, -1.0,
                                                   ((closes - entry) if long else (entry - closes)) / risk))
        avg = float(R.mean())
        fb = sim.first_bar[q]
        t_bars = fb[code == 1]
        s_bars = fb[code == 2]
        med_t = int(np.median(t_bars)) if len(t_bars) else None
        med_s = int(np.median(s_bars)) if len(s_bars) else None
    else:
        out = sim.outcomes[q]
        closes = sim.closes
        n_t, n_s = out.count("target"), out.count("stop")
        n_c = replays - n_t - n_s
        green = sum(1 for o, p in zip(out, closes)
                    if o == "target" or (o == "close" and (p > entry if long else p < entry)))
        Rs = [r_target if o == "target" else -1.0 if o == "stop" else ((p - entry) if long else (entry - p)) / risk
              for o, p in zip(out, closes)]
        avg = statistics.mean(Rs)
        fb = sim.first_bar[q]
        t_bars = sorted(b for b, o in zip(fb, out) if o == "target")
        s_bars = sorted(b for b, o in zip(fb, out) if o == "stop")
        med_t = int(statistics.median(t_bars)) if t_bars else None
        med_s = int(statistics.median(s_bars)) if s_bars else None
    return {"side": side, "entry": entry, "stop": stop, "target": target,
            "p_target": round(n_t / replays, 4), "p_stop": round(n_s / replays, 4),
            "p_neither": round(n_c / replays, 4), "p_green": round(green / replays, 4),
            "avg_R": round(avg, 3), "r_at_target": r_target,
            "median_bar_target": med_t, "median_bar_stop": med_s}


def path_classes(sim, n=SAMPLE_PATHS):
    """For the first n replays (the sample paths): which side each hit first with plans 0 (buy) and 1 (sell)
    on the same bracket: b = buy side, s = sell side, w = one bar hit both, n = neither by the end."""
    a, b = sim.outcomes[0], sim.outcomes[1]
    out = []
    for i in range(min(n, len(a))):
        if sim.engine == "fast":
            x, y = int(a[i]), int(b[i])
            bt, st, nn = x == 1, y == 1, x == 0
        else:
            bt, st, nn = a[i] == "target", b[i] == "target", a[i] == "close"
        out.append("b" if bt else "s" if st else "n" if nn else "w")
    return "".join(out)


def close_stats(sim, replays):
    """Median, 5th / 95th percentile of the price at the end, and the original's 24-bin histogram."""
    if sim.engine == "fast":
        srt = np.sort(sim.closes).tolist()
    else:
        srt = sorted(sim.closes)
    lo_, hi_ = pct(srt, 0.01), pct(srt, 0.99)
    W = (hi_ - lo_) / HIST_BINS
    bins = [0] * HIST_BINS
    for c in srt:
        b = int((c - lo_) / W) if W > 0 else 0
        if 0 <= b < HIST_BINS:
            bins[b] += 1
    return {"median_close": round(pct(srt, 0.5), 2), "p5_close": round(pct(srt, 0.05), 2),
            "p95_close": round(pct(srt, 0.95), 2), "p25_close": round(pct(srt, 0.25), 2),
            "p75_close": round(pct(srt, 0.75), 2),
            "hist": {"lo": round(lo_, 2), "hi": round(hi_, 2), "bins": bins}}


def run_sim(pool, gap, k, last, entry, plans, replays, seed, window, nbars, engine="auto"):
    if not 1 <= replays <= 1000000:
        raise TMError("--replays must be between 1 and 1,000,000")
    if not 0 <= window <= 10:
        raise TMError("--window must be between 0 and 10 bars")
    use_fast = engine == "fast" or (engine == "auto" and np is not None)
    if engine == "fast" and np is None:
        raise TMError("the fast engine needs NumPy (pip install numpy), or use --exact")
    if use_fast:
        if replays * (last - k) > 60000000:
            raise TMError("that many replays would need too much memory; use fewer than %d"
                          % (60000000 // max(1, last - k)))
        return simulate_fast(PoolArrays(pool, gap, nbars), k, last, entry, plans, replays, seed, window)
    return simulate_exact(pool, k, last, entry, plans, replays, seed, window, nbars, gap,
                          keep_paths=max(SAMPLE_PATHS, 800))


# ---------------------------------------------------------------- stops, the ORB rule and the history replay

def tick_away(x, tick, long):
    """Round a stop to the tick, away from the entry: down for a buy, up for a sell."""
    inv = 1.0 / tick
    steps = round(x * inv, 4) if abs(inv - round(inv)) < 1e-9 else round(x / tick, 4)
    n = math.floor(steps) if long else math.ceil(steps)
    return round(n * tick, 2)


def tick_round(x, tick):
    return round(round(x / tick) * tick, 2)


def opening_range(D, n):
    rows = [D[i] for i in range(n)]
    return max(b["h"] for b in rows), min(b["l"] for b in rows)


def rule_stop(rule, oh, ol, entry, long, tick):
    r = rule["stop_rule"]
    if r == "or_mid":
        return tick_away((oh + ol) / 2, tick, long)
    if r in ("or_low", "or_high"):
        return tick_away(ol if long else oh, tick, long)
    frac = rule["stop_pct"] / 100.0
    return tick_away(entry * (1 - frac) if long else entry * (1 + frac), tick, long)


def history_replay(sessions, rule, last, side="buy", market=NSE, tick=None):
    """The plan's rule on every past full session: entry = the first bar after the opening range to
    close beyond it (up to the last bar), then stop first, then target, bar by bar, else the close."""
    tick = tick or market.tick
    long = side == "buy"
    n = rule["or_minutes"] // 5
    trades = []
    for d, D in sessions:
        oh, ol = opening_range(D, n)
        kk = next((i for i in range(n, last + 1) if (D[i]["c"] > oh if long else D[i]["c"] < ol)), None)
        if kk is None:
            continue
        e = round(D[kk]["c"], 2)
        s = rule_stop(rule, oh, ol, e, long, tick)
        risk = (e - s) if long else (s - e)
        if risk <= 0:
            continue
        t = round(e + rule["target_r"] * risk, 2) if long else round(e - rule["target_r"] * risk, 2)
        oc = None
        for b in D[kk + 1:last + 1]:
            if (b["l"] <= s) if long else (b["h"] >= s):
                oc = "stop"
                break
            if (b["h"] >= t) if long else (b["l"] <= t):
                oc = "target"
                break
        cl = D[last]["c"]
        R = ((t - e) if long else (e - t)) / risk if oc == "target" else -1.0 if oc == "stop" else \
            ((cl - e) if long else (e - cl)) / risk
        trades.append({"date": d, "time": clock12(market.open_min + 5 * (kk + 1)), "entry": e, "stop": s,
                       "target": t, "outcome": oc or "close", "R": round(R, 2)})
    return {
        "sessions": len(sessions), "triggered": len(trades), "side": side,
        "target": sum(1 for x in trades if x["outcome"] == "target"),
        "stop": sum(1 for x in trades if x["outcome"] == "stop"),
        "close": sum(1 for x in trades if x["outcome"] == "close"),
        "green": sum(1 for x in trades if x["R"] > 0),
        "avg_R": round(statistics.mean(x["R"] for x in trades), 3) if trades else None,
        "rule": rule, "trades": trades,
    }


def orb_today(day, market, tick, or_minutes=15, target_r=1.0, upto=None):
    """Today's opening-range breakout, as trader-entry + trader-exit would set it: the first 5-minute
    close beyond the 15-minute range, stop at the range midpoint (rounded away to the tick), 1R target.
    Returns {status: forming | waiting | triggered, buy: plan?, sell: plan?, or_high, or_low}."""
    n = or_minutes // 5
    if not day or not all(i in day for i in range(n)):
        return {"status": "forming", "or_minutes": or_minutes,
                "note": "the %d-minute opening range is not complete yet" % or_minutes}
    oh, ol = opening_range(day, n)
    out = {"status": "waiting", "or_minutes": or_minutes, "or_high": oh, "or_low": ol}
    last = max(day) if upto is None else min(max(day), upto)
    for side in ("buy", "sell"):
        long = side == "buy"
        kk = next((i for i in range(n, last + 1) if i in day and (day[i]["c"] > oh if long else day[i]["c"] < ol)),
                  None)
        if kk is None:
            continue
        e = round(day[kk]["c"], 2)
        s = tick_away((oh + ol) / 2, tick, long)
        risk = (e - s) if long else (s - e)
        if risk <= 0:
            continue
        t = round(e + target_r * risk, 2) if long else round(e - target_r * risk, 2)
        actual, at = "open", None
        for i in range(kk + 1, last + 1):
            b = day.get(i)
            if not b:
                continue
            if (b["l"] <= s) if long else (b["h"] >= s):
                actual, at = "stop", clock12(market.open_min + 5 * (i + 1))
                break
            if (b["h"] >= t) if long else (b["l"] <= t):
                actual, at = "target", clock12(market.open_min + 5 * (i + 1))
                break
        out[side] = {"side": side, "entry": e, "entry_bar": kk, "entry_time": clock12(market.open_min + 5 * (kk + 1)),
                     "stop": s, "target": t, "risk": round(risk, 2), "target_r": target_r,
                     "actual_so_far": actual, "actual_at": at}
        out["status"] = "triggered"
    return out


# ---------------------------------------------------------------- verdicts (the original's lines)

def _until12(mc):
    t = mc.get("until") or "15:30"
    return clock12(int(t[:2]) * 60 + int(t[3:]))


def lean(mc):
    pt, ps = mc["p_target"], mc["p_stop"]
    if pt + ps <= 0:
        return None
    r = mc.get("r_at_target") or 1.0
    share, even = pt / (pt + ps), 1.0 / (1.0 + r)
    return share - even, share, even


def verdict(mc):
    pt, ps = mc["p_target"], mc["p_stop"]
    lv = lean(mc)
    if lv is None:
        return "No replay reached the target or the stop by %s: the price at %s decides every one." % (
            _until12(mc), _until12(mc))
    d, share, even = lv
    r = mc.get("r_at_target") or 1.0
    one_r = abs(r - 1.0) < 0.005
    if abs(d) < COIN_FLIP:
        head = "Close to a coin flip" if one_r else "Close to break-even"
    elif abs(d) < STRONG:
        head = "Leans toward the target" if d > 0 else "Leans toward the stop"
    else:
        head = "Strongly toward the target" if d > 0 else "Strongly toward the stop"
    odds = "target first %.1f %% vs stop first %.1f %%" % (100 * pt, 100 * ps)
    if one_r:
        return "%s: %s." % (head, odds)
    return ("%s: at %gR the target has to come first in %.0f %% of the replays that hit one side; "
            "it did in %.0f %% (%s)." % (head, round(r, 2), 100 * even, 100 * share, odds))


def verdict_notes(mc):
    notes = []
    pn = mc.get("p_neither", 0)
    if pn > MANY_NEITHER and lean(mc) is not None:
        notes.append("%.1f %% of the replays hit neither by %s; the price at %s decides those."
                     % (100 * pn, _until12(mc), _until12(mc)))
    lv = lean(mc)
    avg = mc.get("avg_R")
    if lv and abs(lv[0]) >= COIN_FLIP and avg is not None and avg != 0 and (avg > 0) != (lv[0] > 0):
        notes.append("Average R is %+.3f all the same: the replays that hit neither pull it the other way." % avg)
    return notes


def bns_reading(buy, sell, neither, until_label):
    """The two-sided verdict: the buy side's share of the replays that hit one side against 50 %,
    with the original's 5 and 15 point thresholds. Returns (signal, line, notes, gap)."""
    if buy + sell <= 0:
        return ("NEUTRAL", "No replay moved a full bracket either way by %s: the price at %s decides every one."
                % (until_label, until_label), [], 0.0)
    share = buy / (buy + sell)
    gap = share - 0.5
    if abs(gap) < COIN_FLIP:
        signal, head = "NEUTRAL", "Close to a coin flip"
    elif abs(gap) < STRONG:
        signal = "LEAN BUY" if gap > 0 else "LEAN SELL"
        head = "Leans toward the buy side" if gap > 0 else "Leans toward the sell side"
    else:
        signal = "STRONG BUY" if gap > 0 else "STRONG SELL"
        head = "Strongly toward the buy side" if gap > 0 else "Strongly toward the sell side"
    line = "%s: buy side first %.1f %% vs sell side first %.1f %%." % (head, 100 * buy, 100 * sell)
    notes = []
    if neither > MANY_NEITHER:
        notes.append("%.1f %% of the replays hit neither side by %s; the price at %s decides those."
                     % (100 * neither, until_label, until_label))
    return signal, line, notes, round(gap, 4)


# ---------------------------------------------------------------- brackets and volatility

def _pvar(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    m = sum(vals) / n
    return sum((v - m) * (v - m) for v in vals) / n


def slot_sigma(pool, gap, k, last, window, nbars):
    """Standard deviation of log(price at the end / entry) implied by the pool, bar by bar
    (each bar's spread pooled over its +-window slots, as the draws are)."""
    logs = [[math.log(b[3]) for b in pool[j]] if j else [] for j in range(nbars)]
    var = 0.0
    for i in range(k + 1, last + 1):
        if i == 0:
            vals = [math.log(g[3]) for g in gap]
        else:
            lo, hi = max(1, i - window), min(nbars - 1, i + window)
            vals = [v for j in range(lo, hi + 1) for v in logs[j]]
        var += _pvar(vals)
    return math.sqrt(var)


def adjust_corporate_actions(rows, lo=0.67, hi=1.5, offset=19800):
    """Back-adjust the bars before an overnight gap that can only be a corporate action (a demerger
    such as Tata Motors' in October 2025, or an unadjusted split or bonus): first open / previous close
    below `lo` or above `hi`. Earlier prices are scaled so that day's gap is not mistaken for a move.
    Returns (rows, events)."""
    if not rows:
        return rows, []
    events = []
    prev_day = (int(rows[0][0]) + offset) // 86400
    for i in range(1, len(rows)):
        day = (int(rows[i][0]) + offset) // 86400
        if day != prev_day:
            pc_ = rows[i - 1][4]
            if pc_:
                r = rows[i][1] / pc_
                if r < lo or r > hi:
                    events.append((i, r))
            prev_day = day
    if not events:
        return rows, []
    out = list(rows)
    cum, fi = 1.0, len(events) - 1
    for j in range(len(rows) - 1, -1, -1):
        while fi >= 0 and events[fi][0] > j:
            cum *= events[fi][1]
            fi -= 1
        if cum != 1.0:
            t, o, h, l, c = rows[j][:5]
            v = rows[j][5] if len(rows[j]) > 5 else 0
            out[j] = (t, o * cum, h * cum, l * cum, c * cum, v / cum)
    info = [{"date": nse_data.ist_date(rows[i][0]).isoformat(), "factor": round(r, 4)} for i, r in events]
    return out, info


def orb_risk_frac(sessions, or_minutes=15):
    n = or_minutes // 5
    fr = []
    for _, D in sessions:
        oh, ol = opening_range(D, n)
        mid = (oh + ol) / 2
        if mid > 0:
            fr.append((oh - ol) / 2 / mid)
    return statistics.median(fr) if fr else None


def bracket_size(spec, entry, tick, sigma, sessions):
    """spec: adaptive (half the expected move to the end, the default), orb (the stock's typical
    opening-range risk), pct:X, abs:X, sigma:X (X times the expected move)."""
    spec = (spec or "adaptive").strip().lower()
    if spec == "adaptive":
        d, label = 0.5 * sigma * entry, "half the expected move by the end"
    elif spec.startswith("sigma:"):
        x = float(spec.split(":", 1)[1])
        d, label = x * sigma * entry, "%g x the expected move by the end" % x
    elif spec == "orb":
        f = orb_risk_frac(sessions) or 0.004
        d, label = f * entry, "the typical 15-min opening-range risk (half the range)"
    elif spec.startswith("pct:"):
        x = float(spec.split(":", 1)[1])
        d, label = x / 100.0 * entry, "%g %% of the price" % x
    elif spec.startswith("abs:"):
        d, label = float(spec.split(":", 1)[1]), "a fixed amount"
    else:
        raise TMError("--bracket is adaptive, orb, pct:X, abs:X or sigma:X (got %r)" % spec)
    if not d > 0:
        raise TMError("the bracket must be above zero")
    d = max(tick, tick_round(d, tick))
    return d, label


# ---------------------------------------------------------------- pattern archetypes

def _shape_label(c, s, next_session=False):
    """Name a centroid path (relative moves, starting at 0) from its end, its early move, its peak and
    its trough. next_session: the first step is the overnight gap, so a fast early move is a gap."""
    T = len(c) - 1
    end = c[-1]
    early = c[max(1, int(round(T * 0.1)))]
    peak, trough = max(c), min(c)
    tp, tt = c.index(peak) / T, c.index(trough) / T
    thr = 0.35 * s
    jump_up = "Gap up and hold" if next_session else "Quick pop and hold"
    jump_dn = "Gap down and stay down" if next_session else "Quick drop and stay down"
    if end >= thr:
        if trough <= -thr and tt < 0.6:
            return "Dip, then rally (V)"
        if early >= 0.6 * end and peak - end < thr:
            return jump_up
        if peak - end >= thr and tp < 0.75:
            return "Rally, then fade"
        return "Steady climb"
    if end <= -thr:
        if peak >= thr and tp < 0.6:
            return "Pop, then sell-off"
        if early <= 0.6 * end and end - trough < thr:
            return jump_dn
        if end - trough >= thr and tt < 0.75:
            return "Sell-off, then bounce"
        return "Steady slide"
    if peak >= thr and tp < 0.7:
        return "Pop, then fade back"
    if trough <= -thr and tt < 0.7:
        return "Dip, then recover"
    return "Sideways chop"


def archetypes(sim, entry, sigma, times, k=5, seed=19, sample=3000, points=32, next_session=False):
    """Group the replays into k typical future shapes (k-means on the paths, each path as % moves from
    the entry). Each: label, odds, the centroid path, a 10-90 % envelope and a sparkline."""
    if sim.engine == "fast":
        M = sim.matrix
        rng = np.random.default_rng(seed + 1)
        take = rng.choice(M.shape[0], size=min(sample, M.shape[0]), replace=False)
        X = M[take] / entry - 1.0
        T = X.shape[1]
        cols = np.unique(np.linspace(0, T - 1, min(points, T)).round().astype(int))
        Z = X[:, cols]
        n = Z.shape[0]
        k = min(k, n)
        # k-means++ init, fixed seed
        cent = [Z[rng.integers(n)]]
        for _ in range(1, k):
            d2 = np.min([((Z - c) ** 2).sum(1) for c in cent], axis=0)
            p = d2 / d2.sum() if d2.sum() > 0 else None
            cent.append(Z[rng.choice(n, p=p)])
        C = np.array(cent)
        lab = np.zeros(n, dtype=int)
        for _ in range(40):
            D = ((Z[:, None, :] - C[None, :, :]) ** 2).sum(2)
            new = D.argmin(1)
            if (new == lab).all() and _ > 0:
                break
            lab = new
            for j in range(k):
                m = lab == j
                if m.any():
                    C[j] = Z[m].mean(0)
        out = []
        for j in range(k):
            m = lab == j
            if not m.any():
                continue
            members = X[m]
            cen = members.mean(0)
            lo = np.percentile(members, 10, axis=0)
            hi = np.percentile(members, 90, axis=0)
            out.append({"prob": float(m.mean()), "centroid": cen.tolist(), "lo": lo.tolist(), "hi": hi.tolist(),
                        "end_med": float(np.median(members[:, -1]))})
    else:
        paths = sim.kept_paths or sim.sample_paths
        X = [[p / entry - 1.0 for p in path] for path in paths]
        T = len(X[0])
        cols = sorted(set(int(round(x)) for x in [i * (T - 1) / (min(points, T) - 1) for i in range(min(points, T))]))
        Z = [[row[c] for c in cols] for row in X]
        n = len(Z)
        k = min(k, n)
        rng = random.Random(seed + 1)
        C = [list(Z[i]) for i in rng.sample(range(n), k)]
        lab = [0] * n
        for it in range(30):
            new = [min(range(k), key=lambda j: sum((a - b) ** 2 for a, b in zip(z, C[j]))) for z in Z]
            if new == lab and it:
                break
            lab = new
            for j in range(k):
                mem = [Z[i] for i in range(n) if lab[i] == j]
                if mem:
                    C[j] = [sum(col) / len(mem) for col in zip(*mem)]
        out = []
        for j in range(k):
            mem = [X[i] for i in range(n) if lab[i] == j]
            if not mem:
                continue
            cen = [sum(col) / len(mem) for col in zip(*mem)]
            lo = [sorted(col)[int(0.1 * (len(col) - 1))] for col in zip(*mem)]
            hi = [sorted(col)[int(0.9 * (len(col) - 1))] for col in zip(*mem)]
            ends = sorted(r[-1] for r in mem)
            out.append({"prob": len(mem) / n, "centroid": cen, "lo": lo, "hi": hi, "end_med": ends[len(ends) // 2]})
    every = [v for a in out for v in a["centroid"]]
    g_lo, g_hi = min(every + [0.0]), max(every + [0.0])     # one scale for all shapes, so a chop looks flat
    g_span = g_hi - g_lo
    for a in out:
        a["label"] = _shape_label(list(a["centroid"]), sigma, next_session)
        a["end_pct"] = round(100 * a["end_med"], 2)
        a["prob"] = round(a["prob"], 4)
        c = list(a["centroid"])
        idx = [int(round(i * (len(c) - 1) / 15.0)) for i in range(16)]
        vals = [c[i] for i in idx]
        a["spark"] = "".join(SPARK[min(7, int((v - g_lo) / g_span * 8))] if g_span > 1e-12 else SPARK[3]
                             for v in vals)
        a["centroid"] = [round(entry * (1 + v), 2) for v in a["centroid"]]
        a["lo"] = [round(entry * (1 + v), 2) for v in a["lo"]]
        a["hi"] = [round(entry * (1 + v), 2) for v in a["hi"]]
        i_peak = max(range(len(c)), key=lambda i: c[i])
        i_trough = min(range(len(c)), key=lambda i: c[i])
        a["peak_time"], a["trough_time"] = times[i_peak], times[i_trough]
        a.pop("end_med", None)
    out.sort(key=lambda a: -a["prob"])
    seen = {}
    for a in out:
        seen[a["label"]] = seen.get(a["label"], 0) + 1
    for a in out:
        if seen[a["label"]] > 1:
            a["label"] = "%s (%+.1f %%)" % (a["label"], a["end_pct"])
    return out


# ---------------------------------------------------------------- the plan mode (the original, NSE)

def _num(v, what):
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise TMError("the plan needs a number for %s, got %r" % (what, v))
    if not x > 0 or math.isinf(x):
        raise TMError("the plan's %s must be a positive price, got %r" % (what, v))
    return x


def normalize_plan(raw, src="flags", market=NSE):
    sym = str(raw.get("symbol") or "").strip().upper()
    if not re.match(r"^[A-Z][A-Z0-9&.\-]{0,19}$", sym):
        raise TMError("the plan needs a ticker symbol, got %r" % raw.get("symbol"))
    side = str(raw.get("side") or "buy").lower()
    if side not in ("buy", "sell"):
        raise TMError("side must be buy or sell, got %r" % raw.get("side"))
    interval = str(raw.get("interval") or "5m")
    if interval != "5m":
        raise TMError("5-minute bars only (the plan says %s): 1-minute bars give too few sessions for a "
                      "fair replay pool" % interval)
    try:
        date = datetime.date.fromisoformat(str(raw.get("date") or "")).isoformat()
    except ValueError:
        raise TMError("the plan needs a date like 2026-12-09, got %r" % raw.get("date"))
    entry, stop, target = (_num(raw.get(k), k) for k in ("entry", "stop", "target"))
    long = side == "buy"
    if long and not stop < entry < target:
        raise TMError("a buy needs stop < entry < target (got stop %s, entry %s, target %s)" % (stop, entry, target))
    if not long and not target < entry < stop:
        raise TMError("a sell needs target < entry < stop (got target %s, entry %s, stop %s)" % (target, entry, stop))
    k = None
    if raw.get("entry_time"):
        close_min = parse_clock(raw["entry_time"], "entry_time", market)
        if (close_min - market.open_min) % 5:
            raise TMError("entry_time %s is not on the 5-minute grid (use the bar's close, e.g. 10:15 AM)"
                          % raw["entry_time"])
        k = (close_min - market.open_min) // 5 - 1
    if raw.get("entry_bar") is not None:
        try:
            kb = int(raw["entry_bar"])
        except (TypeError, ValueError):
            raise TMError("entry_bar must be a bar number, got %r" % raw["entry_bar"])
        if k is not None and kb != k:
            raise TMError("the plan disagrees with itself: entry_bar %d but entry_time %s is bar %d"
                          % (kb, raw["entry_time"], k))
        k = kb
    if k is None:
        raise TMError("the plan needs entry_time (the entry bar's close, e.g. 10:15 AM) or entry_bar")
    if not 0 <= k <= market.bars - 2:
        raise TMError("the entry must close between %s and %s to leave bars to replay (got %s)"
                      % (clock12(market.open_min + 5), clock12(market.close_min - 5),
                         clock12(market.open_min + 5 * (k + 1))))
    orng = raw.get("opening_range") or {}
    or_min = orng.get("minutes", 15) if isinstance(orng, dict) else 15
    try:
        or_min = int(or_min)
    except (TypeError, ValueError):
        raise TMError("opening_range.minutes must be a number")
    if or_min < 5 or or_min % 5 or or_min >= market.bars * 5:
        raise TMError("opening_range.minutes must be a multiple of 5 (got %s)" % or_min)
    risk = (entry - stop) if long else (stop - entry)
    return {"symbol": sym, "side": side, "date": date, "setup": str(raw.get("setup") or "orb"),
            "entry": entry, "entry_time": clock12(market.open_min + 5 * (k + 1)), "entry_bar": k,
            "stop": stop, "target": target, "risk_per_share": round(risk, 2),
            "target_r": round(((target - entry) if long else (entry - target)) / risk, 2),
            "opening_range": dict(orng, minutes=or_min) if isinstance(orng, dict) else {"minutes": or_min},
            "stop_rule": str(raw.get("stop_rule") or "auto"), "interval": "5m",
            "flat_by": raw.get("flat_by"), "from": src}


def resolve_rule(plan, entry_day, tick):
    if plan["setup"].lower() != "orb":
        return None
    long = plan["side"] == "buy"
    n = plan["opening_range"]["minutes"] // 5
    rule = {"setup": "orb", "or_minutes": plan["opening_range"]["minutes"], "stop_rule": plan["stop_rule"],
            "target_r": plan["target_r"], "stop_pct": round(100.0 * plan["risk_per_share"] / plan["entry"], 4)}
    far = "or_low" if long else "or_high"
    if rule["stop_rule"] == "auto":
        rule["stop_rule"] = "pct"
        if all(i in entry_day for i in range(n)):
            oh, ol = opening_range(entry_day, n)
            if abs(tick_away((oh + ol) / 2, tick, long) - plan["stop"]) < tick / 2:
                rule["stop_rule"] = "or_mid"
            elif abs(tick_away(ol if long else oh, tick, long) - plan["stop"]) < tick / 2:
                rule["stop_rule"] = far
    elif rule["stop_rule"] in ("or_low", "or_high") and rule["stop_rule"] != far:
        rule["stop_rule"] = "pct"
    elif rule["stop_rule"] not in ("or_mid", far):
        rule["stop_rule"] = "pct"
    if rule["stop_rule"] != "pct":
        del rule["stop_pct"]
    return rule


def _until_last(until, market, date, start_bar):
    end_min = market.end_min(date)
    early = date in market.early
    until_min = end_min if until is None else parse_clock(until, "--until", market)
    if (until_min - market.open_min) % 5 or until_min > end_min:
        raise TMError("--until must be on the 5-minute grid and no later than %s%s"
                      % (clock12(end_min), " (an early close)" if early else ""))
    last = (until_min - market.open_min) // 5 - 1
    if last <= start_bar:
        raise TMError("--until %s leaves nothing to replay" % clock12(until_min))
    return until_min, last


def time_machine(rows, plan, now_utc, replays=10000, seed=19, window=2, until=None, source="upstox",
                 market=NSE, tick=None, engine="auto", data_time=None, data_symbol=None, sessions=None):
    """The original trader-timemachine run, for a plan (entry, stop, target, entry bar) on NSE."""
    tick = tick or market.tick
    sym = plan["symbol"]
    if data_symbol and data_symbol.upper() != sym.replace(".", "-"):
        raise TMError("the data is for %s but the plan is for %s" % (data_symbol.upper(), sym))
    if market is NSE:
        rows, _ca = adjust_corporate_actions(rows)
    bars, dropped = parse_bars(rows, now_utc, market, data_time)
    if not bars:
        raise TMError("no complete 5-minute bars for %s in the data" % sym)
    k = plan["entry_bar"]
    until_min, last = _until_last(until, market, plan["date"], k)
    days = split_sessions(bars)
    entry_day = days.get(plan["date"], {})
    if k not in entry_day:
        reason = ("no bars for that day" if not entry_day else
                  "the data stops at the %s bar" % entry_day[max(entry_day)]["start"])
        raise TMError("the entry is not in the data: no complete %s bar (closing %s) on %s for %s (%s)"
                      % (clock24(market.open_min + 5 * k), plan["entry_time"], plan["date"], sym, reason))
    eb = entry_day[k]
    warn = []
    if not eb["l"] - tick <= plan["entry"] <= eb["h"] + tick:
        warn.append("the plan's entry %.2f is outside that bar's range %.2f to %.2f" % (plan["entry"], eb["l"], eb["h"]))
    allfull, short = full_sessions(days, plan["date"], market.bars)
    pool_sessions = allfull[-sessions:] if sessions else allfull
    if len(pool_sessions) < MIN_SESSIONS:
        raise TMError("only %d full session(s) of %s before %s in the data; the time machine needs at least %d"
                      % (len(pool_sessions), sym, plan["date"], MIN_SESSIONS))
    pool = build_pool(pool_sessions, market.bars)
    sim = run_sim(pool, None, k, last, plan["entry"], [(plan["side"], plan["stop"], plan["target"])],
                  replays, seed, window, market.bars, engine)
    mc = plan_stats(sim, 0, plan["entry"], plan["stop"], plan["target"], plan["side"], replays)
    mc.update(close_stats(sim, replays))
    for key in ("side", "entry", "stop", "target", "p25_close", "p75_close"):
        mc.pop(key, None)
    mc.update(replays=replays, seed=seed, window=window, bars_left=last - k, engine=sim.engine,
              band_paths=sim.band_paths, bands=sim.bands, sample_paths=sim.sample_paths,
              until=clock24(until_min), pool_sessions=len(pool_sessions), pool_from=pool_sessions[0][0],
              pool_to=pool_sessions[-1][0],
              band_times=[clock24(market.open_min + 5 * (j + 1)) for j in range(k, last + 1)])
    mc["hist"] = mc.pop("hist")
    rule = resolve_rule(plan, entry_day, tick)
    plan_out = {kk: v for kk, v in plan.items() if v is not None}
    if rule:
        plan_out["stop_rule"] = rule["stop_rule"]
        history = history_replay(pool_sessions, rule, last, plan["side"], market, tick)
    else:
        history = {"sessions": len(pool_sessions), "triggered": 0, "rule": None, "trades": [],
                   "note": "skipped: the history replay knows the opening-range breakout (orb) only, "
                           "this plan's setup is %r" % plan["setup"]}
    last_bar = bars[-1]
    return {
        "created_by": "nse-timemachine", "version": VERSION,
        "created_at": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "source": source,
        "data": {"symbol": data_symbol or sym, "interval": "5m", "market": market.name,
                 "last_bar": "%s %s %s" % (last_bar["date"], last_bar["start"], market.tz),
                 "dropped": dropped, "short_sessions_left_out": short},
        "plan": plan_out, "mc": mc, "history": history,
        "verdict": verdict(mc), "verdict_notes": verdict_notes(mc), "warnings": warn,
        "note": ("A simulation built from %s's own last %d full sessions. It is not a prediction: results, "
                 "news and big moves can do things those sessions never did. Same seed, same numbers."
                 % (sym, len(pool_sessions))),
    }


def _pool_day_returns(sessions, days, nbars):
    """Each pool session's close against the previous session's close (the tilt the replays inherit)."""
    order = sorted(days)
    prev_of = {d: order[i - 1] for i, d in enumerate(order) if i}
    out = []
    for d, D in sessions:
        p = prev_of.get(d)
        if p and (nbars - 1) in days[p]:
            out.append(D[nbars - 1]["c"] / days[p][nbars - 1]["c"] - 1.0)
    return out


# ---------------------------------------------------------------- the two-sided reading ("now")

def analyze(rows, sym, now_utc=None, mode="auto", entry=None, replays=10000, seed=19, window=2,
            sessions=60, until=None, bracket="adaptive", engine="auto", daily=None, swing_days=5,
            patterns=True, history=True, provider="upstox", market=NSE, lite=False):
    """BUY / NEUTRAL / SELL potentials from the original's replays, with both a buy and a sell bracket
    checked on every replay. mode: auto (rest of today while the market is open, else the next
    session), intraday, next. Returns one JSON-able document."""
    now_utc = now_utc or parse_now(None)
    tick = float(sym.get("tick") or market.tick)
    name = sym.get("symbol") or "?"
    rows, corp = adjust_corporate_actions(rows) if market is NSE else (rows, [])
    bars, dropped = parse_bars(rows, now_utc, market)
    if not bars:
        raise TMError("no complete 5-minute bars for %s" % name)
    days = split_sessions(bars)
    local_now = market.to_local(now_utc)
    today = local_now.date().isoformat()
    tday = days.get(today, {})
    if mode not in ("auto", "intraday", "next"):
        raise TMError("mode is auto, intraday or next")
    intraday = False
    if mode in ("auto", "intraday") and tday:
        kk = max(tday)
        if kk < market.bars - 1:
            intraday = True
    if mode == "intraday" and not intraday:
        raise TMError("no part of today's session to replay for %s (market closed or no bars yet today); "
                      "use the next-session mode" % name)
    last_date = max(days)
    if intraday:
        k = max(tday)
        anchor_bar = tday[k]
        start_price = anchor_bar["c"]
        anchor_time = clock12(market.open_min + 5 * (k + 1))
        anchor_date = today
        pool_full, short = full_sessions(days, today, market.bars)
        horizon = "rest of today's session"
    else:
        k = -1
        ld = days[last_date]
        lb = ld[max(ld)]
        start_price = lb["c"]
        anchor_time = clock12(market.open_min + 5 * (max(ld) + 1))
        anchor_date = last_date
        pool_full, short = full_sessions(days, last_date, market.bars, until_date_inclusive=True)
        horizon = "the next session"
    official = None
    if not intraday and market is NSE:
        # Upstox's 3:35 PM row carries NSE's official close (a 30-minute average), not a trade
        for row in reversed(rows):
            dn, sec = divmod(int(row[0]) + 19800, 86400)
            ds = (datetime.date(1970, 1, 1) + datetime.timedelta(days=dn)).isoformat()
            if ds < anchor_date:
                break
            if ds == anchor_date and sec // 60 > market.close_min:
                official = row[4]
                break
    if entry:
        try:
            start_price = float(entry)
        except (TypeError, ValueError):
            raise TMError("--entry must be a price")
    pool_sessions = pool_full[-sessions:] if sessions else pool_full
    if len(pool_sessions) < MIN_SESSIONS:
        raise TMError("only %d full session(s) of %s in the data; the time machine needs at least %d"
                      % (len(pool_sessions), name, MIN_SESSIONS))
    date_for_end = anchor_date if intraday else "next"
    until_min, last = _until_last(until, market, date_for_end, k)
    pool = build_pool(pool_sessions, market.bars)
    gap = build_gap_pool(pool_sessions, days, market.bars) if k < 0 else None
    drift = _pool_day_returns(pool_sessions, days, market.bars)
    if k < 0 and len(gap or []) < MIN_SESSIONS // 2:
        raise TMError("too few overnight gaps in the data (%d) for a next-session replay" % len(gap or []))
    sigma = slot_sigma(pool, gap, k, last, window, market.bars)
    d, d_label = bracket_size(bracket, start_price, tick, sigma, pool_sessions)
    plans = [("buy", round(start_price - d, 2), round(start_price + d, 2)),
             ("sell", round(start_price + d, 2), round(start_price - d, 2))]
    t0 = time.time()
    sim = run_sim(pool, gap, k, last, start_price, plans, replays, seed, window, market.bars, engine)
    sim_ms = int((time.time() - t0) * 1000)
    bstats = plan_stats(sim, 0, start_price, plans[0][1], plans[0][2], "buy", replays)
    sstats = plan_stats(sim, 1, start_price, plans[1][1], plans[1][2], "sell", replays)
    cstats = close_stats(sim, replays)
    B, S = bstats["p_target"], sstats["p_target"]
    neither = bstats["p_neither"]
    N = round(max(0.0, 1.0 - B - S), 4)
    times = [clock12(market.open_min + 5 * (j + 1)) for j in range(k, last + 1)]
    until_label = clock12(until_min)
    signal, line, notes, gap_pts = bns_reading(B, S, neither, until_label)
    green = bstats["p_green"]

    def when(bar):
        return times[bar + 1] if bar is not None and bar + 1 < len(times) else None
    doc = {
        "created_by": "nse-timemachine", "version": VERSION, "kind": "now",
        "created_at": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "symbol": name, "name": sym.get("name"), "industry": sym.get("industry"), "tv": sym.get("tv"),
        "nifty50": bool(sym.get("nifty50", True)), "is_index": bool(sym.get("is_index")), "tick": tick,
        "data": {"provider": provider, "interval": "5m", "market": market.name,
                 "last_bar": "%s %s %s" % (bars[-1]["date"], bars[-1]["start"], market.tz),
                 "sessions_available": len(pool_full), "dropped": dropped,
                 "short_sessions_left_out": short[-8:], "corporate_actions": corp},
        "mode": "intraday" if intraday else "next", "horizon": horizon,
        "anchor": {"price": start_price, "date": anchor_date, "time": anchor_time, "bar": k,
                   "from_live_price": bool(entry), "official_close": official},
        "params": {"replays": replays, "seed": seed, "window": window, "pool_sessions": len(pool_sessions),
                   "pool_from": pool_sessions[0][0], "pool_to": pool_sessions[-1][0],
                   "gap_sessions": len(gap) if gap else 0, "until": clock24(until_min),
                   "bars_left": last - k, "engine": sim.engine, "sim_ms": sim_ms,
                   "bracket": {"spec": bracket, "size": d, "pct": round(100 * d / start_price, 3),
                               "label": d_label, "up": plans[0][2], "down": plans[0][1]},
                   "expected_move_pct": round(100 * sigma, 3),
                   "pool_avg_day_pct": round(100 * statistics.mean(drift), 3) if drift else None,
                   "pool_up_days": round(sum(1 for x in drift if x > 0) / len(drift), 3) if drift else None},
        "potentials": {"buy": B, "neutral": N, "sell": S, "neither": neither,
                       "whipsaw": round(max(0.0, N - neither), 4), "green": green,
                       "signal": signal, "lean": gap_pts,
                       "buy_by": when(bstats["median_bar_target"]), "sell_by": when(sstats["median_bar_target"])},
        "plans": {"buy": bstats, "sell": sstats},
        "mc": dict(cstats, bands=sim.bands, band_times=[t for t in times], band_paths=sim.band_paths,
                   sample_paths=sim.sample_paths if not lite else sim.sample_paths[:40],
                   sample_classes=path_classes(sim, SAMPLE_PATHS if not lite else 40)),
        "verdict": line, "verdict_notes": notes,
        "note": ("A simulation built from %s's own last %d full sessions of 5-minute bars. It is not a "
                 "prediction: results, news and big moves can do things those sessions never did. "
                 "Same seed, same numbers (seed %d)." % (name, len(pool_sessions), seed)),
    }
    if patterns and not lite:
        try:
            doc["archetypes"] = archetypes(sim, start_price, sigma, times, seed=seed, next_session=not intraday)
        except Exception as e:  # a shape summary must never break a run
            doc["archetypes"] = []
            doc["archetypes_error"] = str(e)
    if history:
        rule = {"setup": "orb", "or_minutes": 15, "stop_rule": "or_mid", "target_r": 1.0}
        hist_last = min(last, market.bars - 1)
        doc["history"] = {"long": history_replay(pool_sessions, rule, hist_last, "buy", market, tick),
                          "short": history_replay(pool_sessions, rule, hist_last, "sell", market, tick)}
        if lite:
            for h in doc["history"].values():
                h.pop("trades", None)
    if intraday:
        doc["orb_today"] = orb_today(tday, market, tick)
    if daily:
        try:
            doc["swing"] = swing(daily, sym, days=swing_days, replays=replays, seed=seed, engine=engine,
                                 entry=start_price if intraday else None, lite=lite)
        except TMError as e:
            doc["swing"] = {"error": str(e)}
    return doc


# ---------------------------------------------------------------- swing (daily bars)

def swing(daily_rows, sym, days=5, replays=10000, seed=19, lookback=500, bracket="adaptive", engine="auto",
          entry=None, lite=False):
    """The same idea on daily bars: each of the next `days` sessions drawn whole (open, high, low,
    close as ratios to the day before) from the stock's own last `lookback` sessions."""
    rows, corp = adjust_corporate_actions(sorted(daily_rows))
    if len(rows) < 60:
        raise TMError("swing needs at least 60 daily bars, got %d" % len(rows))
    today_ist = nse_data.ist_now().date()
    complete = [r for r in rows if nse_data.ist_date(r[0]) < today_ist or nse_data.market_phase() == "closed"]
    complete = complete[-(lookback + 1):]
    pool = []
    for a, b in zip(complete, complete[1:]):
        pc = a[4]
        if pc > 0:
            pool.append((b[1] / pc, b[2] / pc, b[3] / pc, b[4] / pc))
    start = float(entry) if entry else rows[-1][4]
    tick = float(sym.get("tick") or 0.05)
    logs = [math.log(p[3]) for p in pool]
    sigma = statistics.pstdev(logs) * math.sqrt(days)
    d, d_label = bracket_size(bracket, start, tick, sigma, [])
    up, dn = start + d, start - d
    use_fast = engine == "fast" or (engine == "auto" and np is not None)
    if use_fast:
        A = np.asarray(pool)
        rng = np.random.default_rng(seed)
        S = rng.integers(0, len(pool), size=(replays, days))
        C = A[S, 3]
        closes = start * np.cumprod(C, axis=1)
        prev = np.concatenate([np.full((replays, 1), start), closes[:, :-1]], axis=1)
        hi, lo = prev * A[S, 1], prev * A[S, 2]
        u, w = hi >= up, lo <= dn
        anyh = u | w
        has = anyh.any(1)
        first = anyh.argmax(1)
        r = np.arange(replays)
        uu, ww = u[r, first], w[r, first]
        B = float((has & uu & ~ww).mean())
        Sx = float((has & ww & ~uu).mean())
        neither = float((~has).mean())
        full = np.concatenate([np.full((replays, 1), start), closes], axis=1)
        srt = np.sort(full, axis=0)
        bands = [[round(float(srt[min(replays - 1, int(q * replays)), j]), 2) for q in BAND_Q]
                 for j in range(full.shape[1])]
        finals = np.sort(closes[:, -1])
        green = float((closes[:, -1] > start).mean())
        med, p5, p95 = (float(finals[min(replays - 1, int(q * replays))]) for q in (0.5, 0.05, 0.95))
        paths = np.round(full[:60], 2).tolist()
    else:
        rng = random.Random(seed)
        nb = ns = nn = 0
        allp, finals = [], []
        for n in range(replays):
            p = start
            hit = None
            path = [start]
            for _ in range(days):
                o, h, l, c = rng.choice(pool)
                hi, lo, cl = p * h, p * l, p * c
                if hit is None:
                    a_, b_ = hi >= up, lo <= dn
                    if a_ and b_:
                        hit = "both"
                    elif a_:
                        hit = "buy"
                    elif b_:
                        hit = "sell"
                p = cl
                path.append(p)
            nb += hit == "buy"
            ns += hit == "sell"
            nn += hit is None
            finals.append(p)
            if n < BAND_PATHS:
                allp.append(path)
        B, Sx, neither = nb / replays, ns / replays, nn / replays
        bands = []
        for j in range(days + 1):
            col = sorted(pp[j] for pp in allp)
            bands.append([round(pct(col, q), 2) for q in BAND_Q])
        finals.sort()
        green = sum(1 for x in finals if x > start) / replays
        med, p5, p95 = pct(finals, 0.5), pct(finals, 0.05), pct(finals, 0.95)
        paths = [[round(x, 2) for x in pp] for pp in allp[:60]]
    N = max(0.0, 1.0 - B - Sx)
    label = "%d sessions" % days
    signal, line, notes, gap_pts = bns_reading(B, Sx, neither, "the %s close" % _nth(days))
    last_day = nse_data.ist_date(rows[-1][0])
    future, dd = [], last_day
    while len(future) < days:
        dd += datetime.timedelta(days=1)
        if dd.weekday() < 5:
            future.append(dd.isoformat())
    out = {"days": days, "horizon": label, "anchor": {"price": start, "date": last_day.isoformat()},
           "pool_days": len(pool), "pool_from": nse_data.ist_date(complete[1][0]).isoformat() if len(complete) > 1 else None,
           "pool_to": nse_data.ist_date(complete[-1][0]).isoformat(),
           "bracket": {"size": d, "pct": round(100 * d / start, 3), "label": d_label, "up": round(up, 2),
                       "down": round(dn, 2)},
           "potentials": {"buy": round(B, 4), "neutral": round(N, 4), "sell": round(Sx, 4),
                          "neither": round(neither, 4), "green": round(green, 4), "signal": signal, "lean": gap_pts},
           "median_close": round(med, 2), "p5_close": round(p5, 2), "p95_close": round(p95, 2),
           "bands": bands, "dates": [last_day.isoformat()] + future, "verdict": line, "verdict_notes": notes,
           "expected_move_pct": round(100 * sigma, 3), "replays": replays, "seed": seed,
           "corporate_actions": corp}
    if not lite:
        out["sample_paths"] = paths
    return out


def _nth(n):
    return "%d%s" % (n, "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))


# ---------------------------------------------------------------- reliability backtest

def backtest(rows, sym, now_utc=None, tests=40, sessions=60, replays=2000, seed=19, window=2, bracket="adaptive",
             market=NSE):
    """Walk forward over the last `tests` sessions: before each one, run the next-session replay using
    only the sessions before it, then check what really happened with the same bracket."""
    if np is None:
        raise TMError("the backtest needs NumPy (pip install numpy)")
    now_utc = now_utc or parse_now(None)
    tick = float(sym.get("tick") or market.tick)
    rows, _ca = adjust_corporate_actions(rows) if market is NSE else (rows, [])
    bars, _ = parse_bars(rows, now_utc, market)
    days = split_sessions(bars)
    order = sorted(days)
    full = [(d, [days[d][i] for i in range(market.bars)]) for d in order if len(days[d]) == market.bars]
    if len(full) < MIN_SESSIONS + 5:
        raise TMError("not enough full sessions for a backtest (%d)" % len(full))
    idx_of = {d: i for i, d in enumerate(order)}
    results = []
    start_t = max(MIN_SESSIONS, len(full) - tests)
    for t in range(start_t, len(full)):
        d, D = full[t]
        prior = full[max(0, t - sessions):t]
        pi = idx_of[d] - 1
        if pi < 0:
            continue
        prev_day = days[order[pi]]
        if market.bars - 1 not in prev_day:
            continue
        pc = prev_day[market.bars - 1]["c"]
        pool = build_pool(prior, market.bars)
        gap = build_gap_pool(prior, days, market.bars)
        if len(gap) < 10:
            continue
        last = market.bars - 1
        sigma = slot_sigma(pool, gap, -1, last, window, market.bars)
        dd, _ = bracket_size(bracket, pc, tick, sigma, prior)
        plans = [("buy", pc - dd, pc + dd), ("sell", pc + dd, pc - dd)]
        sim = simulate_fast(PoolArrays(pool, gap, market.bars), -1, last, pc, plans, replays, seed + t, window)
        B = float((sim.outcomes[0] == 1).mean())
        S = float((sim.outcomes[1] == 1).mean())
        N = 1 - B - S
        actual = "neutral"
        for b in D:
            u, w = b["h"] >= pc + dd, b["l"] <= pc - dd
            if u and w:
                break
            if u:
                actual = "buy"
                break
            if w:
                actual = "sell"
                break
        results.append({"date": d, "prev_close": pc, "bracket": dd, "buy": round(B, 4), "sell": round(S, 4),
                        "neutral": round(N, 4), "actual": actual,
                        "lean": "buy" if B - S >= 2 * COIN_FLIP * (B + S) else
                        "sell" if S - B >= 2 * COIN_FLIP * (B + S) else "none"})
    if not results:
        raise TMError("no session could be tested")
    n = len(results)
    act = {x: sum(1 for r in results if r["actual"] == x) / n for x in ("buy", "sell", "neutral")}
    pred = {x: sum(r[x] for r in results) / n for x in ("buy", "sell", "neutral")}

    def brier(r, p):
        return sum((p[x] - (1.0 if r["actual"] == x else 0.0)) ** 2 for x in ("buy", "sell", "neutral"))
    b_model = sum(brier(r, r) for r in results) / n
    base = {"buy": (1 - pred["neutral"]) / 2, "sell": (1 - pred["neutral"]) / 2, "neutral": pred["neutral"]}
    b_base = sum(brier(r, base) for r in results) / n
    leaned = [r for r in results if r["lean"] != "none"]
    right = sum(1 for r in leaned if r["lean"] == r["actual"])
    if leaned:
        line = ("Over the last %d sessions the time machine leaned one way %d times and that side came first "
                "%d times (%.0f %%)." % (n, len(leaned), right, 100.0 * right / len(leaned)))
    else:
        line = "Over the last %d sessions the time machine never leaned clearly one way." % n
    skill = 1 - b_model / b_base if b_base > 0 else 0.0
    line += (" Its odds scored %s a plain coin flip (Brier %.3f vs %.3f)."
             % ("better than" if skill > 0.01 else "worse than" if skill < -0.01 else "about the same as",
                b_model, b_base))
    return {"kind": "backtest", "symbol": sym.get("symbol"), "tests": n, "sessions": sessions, "replays": replays,
            "seed": seed, "bracket": bracket, "predicted": {k_: round(v, 4) for k_, v in pred.items()},
            "actual": {k_: round(v, 4) for k_, v in act.items()}, "leaned": len(leaned), "leaned_right": right,
            "brier_model": round(b_model, 4), "brier_coinflip": round(b_base, 4), "skill": round(skill, 4),
            "line": line, "results": results,
            "note": "Next-session replays at the previous close; a small sample, so read it as a rough check."}


# ---------------------------------------------------------------- text output

def pc(x):
    return "%.1f %%" % (100.0 * x)


def report_plan(doc):
    """The original's report, word for word apart from the market."""
    p, m, h = doc["plan"], doc["mc"], doc["history"]
    long = p["side"] == "buy"
    until = clock12(int(m["until"][:2]) * 60 + int(m["until"][3:]))
    wd = WEEKDAYS[datetime.date.fromisoformat(p["date"]).weekday()]
    r = p["target_r"]
    tz = doc.get("data", {}).get("market", "NSE")
    lines = [
        "%s %s, %s %s: entry %.2f at %s (bar %d), stop %.2f, target %.2f (%sR, risk %.2f a share)."
        % (p["symbol"], p["side"], wd, p["date"], p["entry"], p["entry_time"], p["entry_bar"], p["stop"],
           p["target"], ("%g" % r), p["risk_per_share"]),
        "%s replays of the rest of the session, %s to %s (%d five-minute bars), seed %d."
        % ("{:,}".format(m["replays"]), p["entry_time"], until, m["bars_left"], m["seed"]),
        "Each bar is drawn whole from %s's own 5-min bars at the same time of day (+-%d bars) over its last "
        "%d full sessions (%s to %s)." % (p["symbol"], m["window"], m["pool_sessions"], m["pool_from"], m["pool_to"]),
        "",
        "  target first   %s" % pc(m["p_target"]),
        "  stop first     %s" % pc(m["p_stop"]),
        "  neither        %-8s still open at %s" % (pc(m["p_neither"]), until),
        "  green          %-8s target first, or %s the entry at %s" % (pc(m["p_green"]),
                                                                       "above" if long else "below", until),
        "",
        "  Price at %s: median %.2f, 90 %% of replays between %.2f and %.2f."
        % (until, m["median_close"], m["p5_close"], m["p95_close"]),
        "  Average R: %+.3f (R = the %.2f risk: %sR at the target, -1R at the stop)."
        % (m["avg_R"], p["risk_per_share"], ("+%g" % m["r_at_target"])),
        "",
    ]
    if h.get("rule"):
        ru = h["rule"]
        stop_words = {"or_mid": "opening-range midpoint", "or_low": "opening-range low",
                      "or_high": "opening-range high"}.get(ru["stop_rule"], "%.2f %% from the entry" % ru.get("stop_pct", 0))
        if h["triggered"]:
            lines.append("History: the same rule (%d-min opening range, stop at the %s, %gR target) on each of "
                         "those %d real sessions fired %d times: %d target, %d stop, %d neither. Average R %+.3f."
                         % (ru["or_minutes"], stop_words, ru["target_r"], h["sessions"], h["triggered"],
                            h["target"], h["stop"], h["close"], h["avg_R"]))
        else:
            lines.append("History: the same rule never fired in those %d sessions." % h["sessions"])
    else:
        lines.append("History: " + h.get("note", "skipped."))
    lines += ["", doc["verdict"]] + list(doc.get("verdict_notes") or []) + [""]
    for w in doc.get("warnings") or []:
        lines.append("Note: " + w + ".")
    if doc["data"]["short_sessions_left_out"]:
        lines.append("Left out %d short session(s) (half days, special sessions or gaps): %s."
                     % (len(doc["data"]["short_sessions_left_out"]),
                        ", ".join(x["date"] for x in doc["data"]["short_sessions_left_out"])))
    lines.append(doc["note"] + " Repeat this run with --seed %d." % m["seed"])
    if tz != "US":
        lines.append("(%s engine)" % m.get("engine", "?"))
    return lines


def _hist_line(h):
    if not h.get("triggered"):
        return "never fired"
    return "fired %d times: %d target, %d stop, %d neither. Average R %+.3f." % (
        h["triggered"], h["target"], h["stop"], h["close"], h["avg_R"])


def report_now(doc):
    P, pr, m, a = doc["potentials"], doc["params"], doc["mc"], doc["anchor"]
    tk = doc["tick"]
    br = pr["bracket"]
    until = clock12(int(pr["until"][:2]) * 60 + int(pr["until"][3:]))
    head = "%s (%s) · NSE · %s at %s IST, %s%s · data: %s 5-min bars" % (
        doc["symbol"], doc.get("name") or "", rupees(a["price"], tk), a["time"], a["date"],
        " (your live price)" if a.get("from_live_price") else "", doc["data"]["provider"])
    if doc["mode"] == "intraday":
        what = "%s replays of the rest of today, %s to %s IST (%d five-minute bars), seed %d." % (
            "{:,}".format(pr["replays"]), a["time"], until, pr["bars_left"], pr["seed"])
        gapline = ""
    else:
        what = "%s replays of the NEXT session, 9:15 AM to %s IST (%d five-minute bars), seed %d." % (
            "{:,}".format(pr["replays"]), until, pr["bars_left"], pr["seed"])
        gapline = " The opening bar's gap comes from %d real overnight gaps." % pr["gap_sessions"]
    lines = [
        head, what,
        "Each bar is drawn whole from %s's own 5-min bars at the same time of day (+-%d bars) over its last %d full "
        "sessions (%s to %s).%s" % (doc["symbol"], pr["window"], pr["pool_sessions"], pr["pool_from"], pr["pool_to"],
                                    gapline),
        "Bracket: +-%s (%.2f %%) around %s = %s." % (rupees(br["size"], tk), br["pct"],
                                                    rupees(a["price"], tk), br["label"]),
    ]
    oc = a.get("official_close")
    if oc and abs(oc - a["price"]) >= tk and not a.get("from_live_price"):
        lines.append("The replays start from the last trade, %s; NSE's official close, %s, is a 30-minute average."
                     % (rupees(a["price"], tk), rupees(oc, tk)))
    lines += [
        "",
        "  BUY potential   %6s   up %s first (%s)%s" % (
            pc(P["buy"]), rupees(br["size"], tk), rupees(br["up"], tk),
            ", typically by %s" % P["buy_by"] if P.get("buy_by") else ""),
        "  NEUTRAL         %6s   neither by %s (%s), or one bar hit both (%s)" % (
            pc(P["neutral"]), until, pc(P["neither"]), pc(P["whipsaw"])),
        "  SELL potential  %6s   down %s first (%s)%s" % (
            pc(P["sell"]), rupees(br["size"], tk), rupees(br["down"], tk),
            ", typically by %s" % P["sell_by"] if P.get("sell_by") else ""),
        "",
        "  Price at %s: median %s, 90 %% of replays between %s and %s. Green %s (above %s at %s)." % (
            until, rupees(m["median_close"], tk), rupees(m["p5_close"], tk), rupees(m["p95_close"], tk),
            pc(P["green"]), rupees(a["price"], tk), until),
        "  As 1R trades: buy average R %+.3f, sell average R %+.3f." % (
            doc["plans"]["buy"]["avg_R"], doc["plans"]["sell"]["avg_R"]),
        "",
    ]
    if doc.get("archetypes"):
        lines.append("Possible future patterns (the replays grouped into %d shapes):" % len(doc["archetypes"]))
        for x in doc["archetypes"]:
            lines.append("  %5s  %-28s %s  %+.2f %% at %s" % (pc(x["prob"]), x["label"][:28], x["spark"],
                                                             x["end_pct"], until))
        lines.append("")
    if doc.get("history"):
        hl, hs = doc["history"]["long"], doc["history"]["short"]
        lines.append("History, the 15-min opening-range breakout (stop at the range midpoint, 1R) on those %d sessions:"
                     % hl["sessions"])
        lines.append("  long  " + _hist_line(hl))
        lines.append("  short " + _hist_line(hs))
        lines.append("")
    ot = doc.get("orb_today")
    if ot:
        if ot["status"] == "forming":
            lines.append("Today's opening range: still forming.")
        elif ot["status"] == "waiting":
            lines.append("Today's opening range %s to %s: no 5-minute close beyond it yet." % (
                rupees(ot["or_low"], tk), rupees(ot["or_high"], tk)))
        else:
            for side in ("buy", "sell"):
                if side in ot:
                    o = ot[side]
                    lines.append("Today's ORB %s: entry %s at %s, stop %s, target %s; so far: %s%s." % (
                        side, rupees(o["entry"], tk), o["entry_time"], rupees(o["stop"], tk), rupees(o["target"], tk),
                        o["actual_so_far"], " at %s" % o["actual_at"] if o.get("actual_at") else ""))
        lines.append("")
    sw = doc.get("swing")
    if sw and not sw.get("error"):
        sp = sw["potentials"]
        lines.append("Swing (daily bars, next %d sessions, +-%.2f %%): buy %s, neutral %s, sell %s. %s" % (
            sw["days"], sw["bracket"]["pct"], pc(sp["buy"]), pc(sp["neutral"]), pc(sp["sell"]), sw["verdict"]))
        lines.append("")
    lines.append("Signal: %s" % P["signal"])
    lines += [doc["verdict"]] + list(doc.get("verdict_notes") or [])
    lines.append("")
    lines.append(doc["note"] + " (%s engine, %d ms)" % (pr["engine"], pr["sim_ms"]))
    return lines


def render_chart(doc, height=17):
    """ASCII fan chart of the bands: one column per bar."""
    m = doc["mc"]
    bands = m["bands"]
    times = m["band_times"]
    if doc.get("kind") == "now":
        br = doc["params"]["bracket"]
        marks_px = {"up": br["up"], "down": br["down"], "entry": doc["anchor"]["price"]}
        title = "%s, %s replay paths from %s (seed %d)" % (doc["symbol"], "{:,}".format(m.get("band_paths", 0)),
                                                          doc["anchor"]["time"], doc["params"]["seed"])
    else:
        p = doc["plan"]
        marks_px = {"target": p["target"], "stop": p["stop"], "entry": p["entry"]}
        title = "%s %s, %s replay paths from the %s entry (seed %d)" % (
            p["symbol"], p["date"], "{:,}".format(m.get("band_paths", BAND_PATHS)), p["entry_time"], m["seed"])
    lo = min([b[0] for b in bands] + list(marks_px.values()))
    hi = max([b[4] for b in bands] + list(marks_px.values()))
    pad = (hi - lo) * 0.04 or 0.01
    lo, hi = lo - pad, hi + pad
    step = (hi - lo) / (height - 1)

    def row(price):
        return max(0, min(height - 1, int(round((hi - price) / step))))
    grid = [[" "] * len(bands) for _ in range(height)]
    for j, b in enumerate(bands):
        r5, r25, r50, r75, r95 = [row(x) for x in b]
        for r in range(r95, r5 + 1):
            grid[r][j] = "."
        for r in range(r75, r25 + 1):
            grid[r][j] = ":"
        grid[r50][j] = "*"
    names = [n for n in marks_px if n != "entry"]
    marks = {row(marks_px[n]): n for n in names}
    if row(marks_px["entry"]) not in marks:
        marks[row(marks_px["entry"])] = "entry"
    for n in names:
        r = row(marks_px[n])
        grid[r] = ["-" if ch == " " else ch for ch in grid[r]]
    out = [title]
    for r in range(height):
        label = marks.get(r)
        price = marks_px.get(label, hi - r * step)
        left = ("%9.2f |" % price) if (label or r in (0, height - 1)) else "          |"
        out.append(left + "".join(grid[r]) + ("  " + label if label else ""))
    axis = [" "] * len(bands)
    for j in sorted({0, len(bands) // 2, len(bands) - 1}):
        t = times[j]
        if ":" in t and len(t) == 5:
            hh, mm = int(t[:2]), t[3:]
            lab = "%d:%s" % (hh % 12 or 12, mm)
        else:
            lab = t.replace(" AM", "").replace(" PM", "")
        s = max(0, min(j, len(bands) - len(lab)))
        axis[s:s + len(lab)] = list(lab)
    out.append("          +" + "-" * len(bands))
    out.append("           " + "".join(axis))
    if doc.get("kind") == "now":
        out.append("* median   : middle half of the paths   . 90 % of the paths   - the buy / sell bracket")
    else:
        out.append("* median   : middle half of the paths   . 90 % of the paths   - stop and target")
    return out


def report_scan(rows, meta):
    lines = ["Nifty 50 time machine scan · %s · %s replays each · seed %d · %s" % (
        meta["horizon"], "{:,}".format(meta["replays"]), meta["seed"], meta["at"]),
        "Sorted by lean (buy side's share of the replays that hit one side, minus 50 %).", "",
        "  #  %-11s %12s  %6s  %6s  %6s  %-12s %s" % ("SYMBOL", "LAST", "BUY", "NEUT", "SELL", "SIGNAL", "SWING (B/S)")]
    for item in rows:
        i, r = item if isinstance(item, tuple) else (rows.index(item) + 1, item)
        if r.get("error"):
            lines.append(" %2d  %-11s  error: %s" % (i, r["symbol"], r["error"][:70]))
            continue
        sw = r.get("swing") or {}
        swp = sw.get("potentials") or {}
        lines.append(" %2d  %-11s %12s  %5.1f%%  %5.1f%%  %5.1f%%  %-12s %s" % (
            i, r["symbol"], rupees(r["price"], r.get("tick", 0.05)), 100 * r["buy"], 100 * r["neutral"],
            100 * r["sell"], r["signal"],
            "%.0f/%.0f" % (100 * swp["buy"], 100 * swp["sell"]) if swp else "-"))
    lines += ["", "Simulated odds from each stock's own last %d sessions, not predictions. Same seed, same numbers."
              % meta["sessions"]]
    return lines


# ---------------------------------------------------------------- scanning many symbols

def scan_one(store, ent, now_utc=None, swing_days=0, **opts):
    """One scan row: the two-sided reading (lite) plus the swing and ORB-history summaries."""
    now_utc = now_utc or parse_now(None)
    sessions = opts.get("sessions", 60)
    r = {"symbol": ent["symbol"], "name": ent.get("name"), "tick": ent.get("tick", 0.05),
         "industry": ent.get("industry")}
    try:
        bars, info = store.bars_5m(ent, sessions=sessions)
        daily = None
        if swing_days:
            try:
                daily = store.bars_daily(ent)[0]
            except nse_data.DataError:
                daily = None
        doc = analyze(bars, ent, now_utc, daily=daily, swing_days=swing_days or 5, patterns=False,
                      provider=info.get("provider", "?"), lite=True, **opts)
        P = doc["potentials"]
        snap = nse_data.snapshot_from_bars(bars) or {}
        r.update(price=snap.get("price") or doc["anchor"]["price"], start=doc["anchor"]["price"],
                 change_pct=snap.get("change_pct"), buy=P["buy"],
                 neutral=P["neutral"], sell=P["sell"], green=P["green"], signal=P["signal"], lean=P["lean"],
                 verdict=doc["verdict"], mode=doc["mode"], median_close=doc["mc"]["median_close"],
                 p5_close=doc["mc"]["p5_close"], p95_close=doc["mc"]["p95_close"],
                 bracket_pct=doc["params"]["bracket"]["pct"], last_bar=doc["data"]["last_bar"],
                 sessions=doc["params"]["pool_sessions"], pool_avg_day_pct=doc["params"].get("pool_avg_day_pct"),
                 spark=snap.get("spark"))
        if doc.get("swing") and not doc["swing"].get("error"):
            r["swing"] = {"potentials": doc["swing"]["potentials"], "days": doc["swing"]["days"]}
        h = doc.get("history") or {}
        if h:
            r["orb_hist"] = {s: {"triggered": h[s]["triggered"], "target": h[s]["target"], "stop": h[s]["stop"],
                                 "avg_R": h[s]["avg_R"]} for s in ("long", "short")}
    except (TMError, nse_data.DataError) as e:
        r["error"] = str(e)
    return r


def scan_rows(store, entries, now_utc=None, swing_days=0, progress=None, **opts):
    """Analyze many symbols (data fetched in parallel first). Returns rows sorted by lean."""
    now_utc = now_utc or parse_now(None)
    sessions = opts.get("sessions", 60)
    errs = store.prefetch(entries, sessions=sessions, daily=bool(swing_days),
                          progress=(lambda d, t, s, e: progress("data", d, t, s, e)) if progress else None)
    rows = []
    for i, ent in enumerate(entries):
        if ent["symbol"] in errs:
            r = {"symbol": ent["symbol"], "name": ent.get("name"), "error": errs[ent["symbol"]]}
        else:
            r = scan_one(store, ent, now_utc, swing_days=swing_days, **opts)
        rows.append(r)
        if progress:
            progress("model", i + 1, len(entries), ent["symbol"], r.get("error"))
    ok = [r for r in rows if not r.get("error")]
    bad = [r for r in rows if r.get("error")]
    ok.sort(key=lambda r: (-(r["lean"]), -r["buy"]))
    return ok + bad


# ---------------------------------------------------------------- commands

def _write(path, doc):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1)
        fh.write("\n")


def _store(a):
    return nse_data.BarStore(cache_dir=a.cache, provider=a.provider, offline=bool(a.offline))


def _rows_for(a, ent):
    if a.offline:
        return _read_offline(a.offline), "offline"
    store = _store(a)
    bars, info = store.bars_5m(ent, sessions=max(a.sessions, 60) + (a.tests if hasattr(a, "tests") else 0))
    return bars, info.get("provider", "?")


def _read_offline(path):
    import gzip
    if not os.path.exists(path):
        raise TMError("no offline file %s" % path)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        doc = json.load(fh)
    if isinstance(doc, dict) and "bars" in doc:
        return [tuple(b) for b in doc["bars"]]
    if isinstance(doc, dict) and "chart" in doc:   # a saved Yahoo chart
        r = doc["chart"]["result"][0]
        q = r["indicators"]["quote"][0]
        return [(ts, q["open"][i], q["high"][i], q["low"][i], q["close"][i], q.get("volume", [0] * (i + 1))[i])
                for i, ts in enumerate(r["timestamp"])]
    raise TMError("%s is not a bars file" % path)


def cmd_now(a):
    ent = nse_data.resolve(a.symbol)
    now = parse_now(a.now)
    rows, provider = _rows_for(a, ent)
    daily = None
    if a.swing and not a.offline:
        try:
            daily = _store(a).bars_daily(ent)[0]
        except nse_data.DataError:
            daily = None
    doc = analyze(rows, ent, now, mode=a.mode, entry=a.entry, replays=a.replays, seed=a.seed, window=a.window,
                  sessions=a.sessions, until=a.until, bracket=a.bracket, engine="exact" if a.exact else "auto",
                  daily=daily, swing_days=a.swing or 5, patterns=not a.no_patterns, provider=provider)
    if a.write:
        _write(a.write, doc)
    if a.json:
        slim = dict(doc, mc={k: v for k, v in doc["mc"].items() if k not in ("sample_paths", "bands")})
        if (slim.get("swing") or {}).get("error"):
            slim.pop("swing", None)
        for h in (slim.get("history") or {}).values():
            h.pop("trades", None)
        print(json.dumps(slim, indent=2, ensure_ascii=False))
    else:
        print("\n".join(report_now(doc)))
        if a.write:
            print("Wrote %s." % a.write)
    return 0


def cmd_run(a):
    now = parse_now(a.now)
    if a.symbol:
        missing = [f for f in ("entry", "stop", "target", "entry_time") if getattr(a, f) is None]
        if missing:
            raise TMError("with --symbol also give %s" % ", ".join("--" + m.replace("_", "-") for m in missing))
        ent = nse_data.resolve(a.symbol)
        raw = {"symbol": ent["symbol"], "side": a.side,
               "date": a.date or NSE.to_local(now).date().isoformat(), "entry": a.entry, "stop": a.stop,
               "target": a.target, "entry_time": a.entry_time, "setup": a.setup,
               "opening_range": {"minutes": a.or_minutes}, "stop_rule": a.stop_rule, "interval": "5m"}
        src = "flags"
    else:
        if not os.path.exists(a.plan):
            raise TMError("no plan at %s: pass --symbol --date --entry --stop --target --entry-time, or run "
                          "`orb SYMBOL --write-plan` first" % a.plan)
        try:
            with open(a.plan, encoding="utf-8") as fh:
                raw = json.load(fh)
        except ValueError as e:
            raise TMError("%s is not valid JSON: %s" % (a.plan, e))
        ent = nse_data.resolve(raw.get("symbol"))
        raw["symbol"] = ent["symbol"]
        src = a.plan
    plan = normalize_plan(raw, src)
    rows, provider = _rows_for(a, ent)
    doc = time_machine(rows, plan, now, a.replays, a.seed, a.window, a.until, provider, NSE, ent.get("tick"),
                       "exact" if a.exact else "auto", sessions=a.sessions)
    if a.write:
        _write(a.write, doc)
    if a.json:
        slim = dict(doc, mc={k: v for k, v in doc["mc"].items() if k != "sample_paths"})
        print(json.dumps(slim, indent=2, ensure_ascii=False))
    else:
        print("\n".join(report_plan(doc)))
        if a.write:
            print("Wrote %s." % a.write)
    return 0


def cmd_orb(a):
    ent = nse_data.resolve(a.symbol)
    now = parse_now(a.now)
    rows, provider = _rows_for(a, ent)
    bars, _ = parse_bars(rows, now, NSE)
    days = split_sessions(bars)
    day = a.date or NSE.to_local(now).date().isoformat()
    if day not in days:
        day = max(days)
    ot = orb_today(days[day], NSE, ent["tick"], or_minutes=a.or_minutes, target_r=a.target_r)
    print("%s %s: %d-minute opening range" % (ent["symbol"], day, a.or_minutes), end="")
    if ot["status"] == "forming":
        print(" still forming.")
        return 0
    print(" %s to %s." % (rupees(ot["or_low"], ent["tick"]), rupees(ot["or_high"], ent["tick"])))
    if ot["status"] == "waiting":
        print("No 5-minute close beyond it yet: waiting. Run again after the next bar closes.")
        return 0
    for side in ("buy", "sell"):
        if side not in ot or (a.side and a.side != side):
            continue
        o = ot[side]
        raw = {"symbol": ent["symbol"], "side": side, "date": day, "entry": o["entry"], "stop": o["stop"],
               "target": o["target"], "entry_bar": o["entry_bar"], "setup": "orb",
               "opening_range": {"minutes": a.or_minutes, "high": ot["or_high"], "low": ot["or_low"]},
               "stop_rule": "or_mid", "interval": "5m"}
        plan = normalize_plan(raw, "orb")
        print("")
        print("Triggered %s at %s: entry %s, stop %s (range midpoint), target %s (%gR). So far: %s%s." % (
            side, o["entry_time"], rupees(o["entry"], ent["tick"]), rupees(o["stop"], ent["tick"]),
            rupees(o["target"], ent["tick"]), a.target_r, o["actual_so_far"],
            " at %s" % o["actual_at"] if o.get("actual_at") else ""))
        doc = time_machine(rows, plan, now, a.replays, a.seed, a.window, a.until, provider, NSE, ent["tick"],
                           "exact" if a.exact else "auto", sessions=a.sessions)
        print("\n".join(report_plan(doc)))
        if a.write_plan:
            _write(a.write_plan if side == "buy" else a.write_plan.replace(".json", "-sell.json"), raw)
            print("Wrote the plan to %s." % a.write_plan)
    return 0


def cmd_swing(a):
    ent = nse_data.resolve(a.symbol)
    if a.offline:
        rows = _read_offline(a.offline)
    else:
        rows = _store(a).bars_daily(ent)[0]
    sw = swing(rows, ent, days=a.days, replays=a.replays, seed=a.seed, bracket=a.bracket,
               engine="exact" if a.exact else "auto", entry=a.entry)
    if a.json:
        sw.pop("sample_paths", None)
        print(json.dumps(sw, indent=2))
        return 0
    P = sw["potentials"]
    tk = ent["tick"]
    print("%s swing time machine: %s replays of the next %d sessions from %s, each day drawn whole from %d real "
          "days (%s to %s), seed %d." % (ent["symbol"], "{:,}".format(sw["replays"]), sw["days"],
                                         rupees(sw["anchor"]["price"], tk), sw["pool_days"], sw["pool_from"],
                                         sw["pool_to"], sw["seed"]))
    print("Bracket +-%s (%.2f %%) = %s." % (rupees(sw["bracket"]["size"], tk), sw["bracket"]["pct"],
                                            sw["bracket"]["label"]))
    print("")
    print("  BUY potential   %6s   up to %s first" % (pc(P["buy"]), rupees(sw["bracket"]["up"], tk)))
    print("  NEUTRAL         %6s" % pc(P["neutral"]))
    print("  SELL potential  %6s   down to %s first" % (pc(P["sell"]), rupees(sw["bracket"]["down"], tk)))
    print("")
    print("  Price after %d sessions: median %s, 90 %% between %s and %s. Green %s." % (
        sw["days"], rupees(sw["median_close"], tk), rupees(sw["p5_close"], tk), rupees(sw["p95_close"], tk),
        pc(P["green"])))
    print("Signal: %s" % P["signal"])
    print("\n".join([sw["verdict"]] + sw["verdict_notes"]))
    print("A simulation from %s's own daily bars, not a prediction." % ent["symbol"])
    return 0


def cmd_backtest(a):
    ent = nse_data.resolve(a.symbol)
    if a.offline:
        rows = _read_offline(a.offline)
    else:
        rows = _store(a).bars_5m(ent, sessions=a.sessions + a.tests + 5)[0]
    bt = backtest(rows, ent, parse_now(a.now), tests=a.tests, sessions=a.sessions, replays=a.replays, seed=a.seed,
                  window=a.window, bracket=a.bracket)
    if a.json:
        print(json.dumps(bt, indent=2))
        return 0
    print("%s reliability check: %d sessions, each replayed %s times from the previous close using only the "
          "sessions before it." % (ent["symbol"], bt["tests"], "{:,}".format(bt["replays"])))
    print("  predicted on average: buy %s, neutral %s, sell %s" % (
        pc(bt["predicted"]["buy"]), pc(bt["predicted"]["neutral"]), pc(bt["predicted"]["sell"])))
    print("  what really happened: buy %s, neutral %s, sell %s" % (
        pc(bt["actual"]["buy"]), pc(bt["actual"]["neutral"]), pc(bt["actual"]["sell"])))
    print(bt["line"])
    print(bt["note"])
    return 0


def cmd_scan(a):
    uni = nse_data.load_universe()
    entries = list(uni["stocks"])
    if a.symbols:
        entries = [nse_data.resolve(s) for s in a.symbols.split(",") if s.strip()]
    store = _store(a)
    now = parse_now(a.now)
    t0 = time.time()

    def prog(stage, d, t, s, e):
        if a.json or not sys.stderr.isatty():
            return
        sys.stderr.write("\r%s %d/%d %-12s" % (stage, d, t, s))
        sys.stderr.flush()
    rows = scan_rows(store, entries, now, swing_days=a.swing, progress=prog, mode=a.mode, replays=a.replays,
                     seed=a.seed, window=a.window, sessions=a.sessions, until=a.until, bracket=a.bracket,
                     engine="exact" if a.exact else "auto")
    if not a.json and sys.stderr.isatty():
        sys.stderr.write("\r" + " " * 40 + "\r")
    ok = [r for r in rows if not r.get("error")]
    horizon = ("rest of today" if ok and ok[0]["mode"] == "intraday" else "next session")
    meta = {"horizon": horizon, "replays": a.replays, "seed": a.seed, "sessions": a.sessions,
            "at": nse_data.ist_now().strftime("%Y-%m-%d %H:%M IST"), "seconds": round(time.time() - t0, 1)}
    out = {"created_by": "nse-timemachine", "kind": "scan", "meta": meta, "rows": rows}
    if a.write:
        _write(a.write, out)
    if a.json:
        print(json.dumps(out, indent=1, ensure_ascii=False))
    else:
        ranked = list(enumerate(rows, 1))
        if a.top and len(ok) > 2 * a.top:     # the strongest buy tilts, then the strongest sell tilts
            ranked = ranked[:a.top] + list(reversed(ranked[len(ok) - a.top:len(ok)]))
        print("\n".join(report_scan(ranked, meta)))
        print("(%d stocks in %.1f s)" % (len(rows), meta["seconds"]))
    return 0


def cmd_chart(a):
    if a.from_file:
        with open(a.from_file, encoding="utf-8") as fh:
            doc = json.load(fh)
    else:
        ent = nse_data.resolve(a.symbol)
        rows, provider = _rows_for(a, ent)
        doc = analyze(rows, ent, parse_now(a.now), mode=a.mode, entry=a.entry, replays=a.replays, seed=a.seed,
                      window=a.window, sessions=a.sessions, until=a.until, bracket=a.bracket,
                      engine="exact" if a.exact else "auto", patterns=False, history=False, provider=provider)
    print("\n".join(render_chart(doc)))
    print("\n".join([doc.get("verdict", "")] + list(doc.get("verdict_notes") or [])))
    return 0


def cmd_search(a):
    for h in nse_data.search(a.query, limit=a.limit):
        print("%-12s %-50s %s" % (h["symbol"], h["name"][:50], "Nifty 50" if h["nifty50"] else ""))
    return 0


def cmd_universe(a):
    if a.refresh:
        uni = nse_data.refresh_universe(nse_data.DATA_DIR)
        print("Refreshed: %d stocks as of %s." % (len(uni["stocks"]), uni["as_of"]))
    uni = nse_data.load_universe()
    print("Nifty 50 (%s, as of %s):" % (uni["source"], uni["as_of"]))
    for s in uni["stocks"]:
        print("  %-12s %-45s tick %-5g %s" % (s["symbol"], s["name"][:45], s["tick"], s["tv"]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="NSE Time Machine: 10,000 replays of the session (nse-timemachine).")
    sub = ap.add_subparsers(dest="cmd")

    def common(p, plan=False):
        p.add_argument("--replays", type=int, default=10000)
        p.add_argument("--seed", type=int, default=19)
        p.add_argument("--window", type=int, default=2, help="draw from the same time of day +- this many bars")
        p.add_argument("--sessions", type=int, default=60, help="how many past full sessions make the pool")
        p.add_argument("--until", help="end each replay at this IST time (default 15:30; 15:15 = MIS square-off)")
        p.add_argument("--exact", action="store_true", help="the original's pure-Python draws instead of NumPy")
        p.add_argument("--offline", metavar="FILE", help="bars from a saved file instead of the network")
        p.add_argument("--now", help='pretend it is this IST time, e.g. "2026-12-09 10:15"')
        p.add_argument("--provider", default="auto", choices=["auto", "upstox", "yahoo"])
        p.add_argument("--cache", help="cache folder (default ~/.cache/nse-timemachine or $NSE_TM_CACHE)")
        p.add_argument("--json", action="store_true")

    def two_sided(p):
        p.add_argument("--mode", default="auto", choices=["auto", "intraday", "next"])
        p.add_argument("--entry", type=float, help="start from this price (e.g. the live TradingView price)")
        p.add_argument("--bracket", default="adaptive", help="adaptive | orb | pct:X | abs:X | sigma:X")

    p = sub.add_parser("now", help="BUY / NEUTRAL / SELL potentials for a stock")
    p.add_argument("symbol")
    common(p)
    two_sided(p)
    p.add_argument("--swing", type=int, nargs="?", const=5, default=0, help="add the daily swing replay (N days)")
    p.add_argument("--no-patterns", action="store_true")
    p.add_argument("--write", nargs="?", const="trader/nse_timemachine.json", metavar="PATH")

    p = sub.add_parser("scan", help="every Nifty 50 stock, ranked by lean")
    common(p)
    two_sided(p)
    p.add_argument("--symbols", help="comma list instead of the Nifty 50")
    p.add_argument("--top", type=int, default=0, help="show only the top and bottom N")
    p.add_argument("--swing", type=int, nargs="?", const=5, default=0)
    p.add_argument("--write", nargs="?", const="trader/nse_scan.json", metavar="PATH")

    p = sub.add_parser("run", help="the original plan mode: entry, stop, target, entry time")
    common(p)
    p.add_argument("--plan", default="trader/plan.json")
    p.add_argument("--symbol")
    p.add_argument("--side", default="buy", choices=["buy", "sell"])
    p.add_argument("--date")
    p.add_argument("--entry", type=float)
    p.add_argument("--stop", type=float)
    p.add_argument("--target", type=float)
    p.add_argument("--entry-time")
    p.add_argument("--setup", default="orb")
    p.add_argument("--or-minutes", type=int, default=15)
    p.add_argument("--stop-rule", default="auto", choices=["auto", "or_mid", "or_low", "or_high", "pct"])
    p.add_argument("--write", nargs="?", const="trader/nse_timemachine.json", metavar="PATH")

    p = sub.add_parser("orb", help="today's opening-range breakout plan and its odds")
    p.add_argument("symbol")
    common(p)
    p.add_argument("--date")
    p.add_argument("--side", choices=["buy", "sell"])
    p.add_argument("--or-minutes", type=int, default=15)
    p.add_argument("--target-r", type=float, default=1.0)
    p.add_argument("--write-plan", nargs="?", const="trader/plan.json", metavar="PATH")

    p = sub.add_parser("swing", help="daily bars: the next N sessions")
    p.add_argument("symbol")
    common(p)
    p.add_argument("--days", type=int, default=5)
    p.add_argument("--entry", type=float)
    p.add_argument("--bracket", default="adaptive")

    p = sub.add_parser("backtest", help="how well the odds matched reality on past sessions")
    p.add_argument("symbol")
    common(p)
    p.add_argument("--tests", type=int, default=40)
    p.add_argument("--bracket", default="adaptive")
    p.set_defaults(replays=2000)

    p = sub.add_parser("chart", help="ASCII fan chart")
    p.add_argument("symbol", nargs="?")
    common(p)
    two_sided(p)
    p.add_argument("--from", dest="from_file", metavar="PATH")

    p = sub.add_parser("search", help="find NSE symbols by name")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=12)

    p = sub.add_parser("universe", help="the Nifty 50 list (--refresh downloads NSE's current list)")
    p.add_argument("--refresh", action="store_true")

    a = ap.parse_args(argv)
    if not a.cmd:
        ap.print_help()
        return 1
    try:
        return {"now": cmd_now, "scan": cmd_scan, "run": cmd_run, "orb": cmd_orb, "swing": cmd_swing,
                "backtest": cmd_backtest, "chart": cmd_chart, "search": cmd_search,
                "universe": cmd_universe}[a.cmd](a)
    except (TMError, nse_data.DataError) as e:
        print("nse_timemachine.py: %s" % e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
