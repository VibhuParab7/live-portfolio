#!/usr/bin/env python3
"""Contrarian 8 and the portfolio backtester for the NSE Time Machine.

Every stock gets a lean from the time machine's 5-day swing replay (each future day drawn whole
from the stock's own last N daily bars): the share of replays that reached the buy side first,
out of those that reached a side, minus one half. Tested on a point-in-time Nifty 50 from
Dec 2021 to Dec 2026 with Zerodha's delivery charges, buying the strongest *lean-sell* readings
and holding them for weeks beat the index; buying the lean-buys did not. Contrarian 8 is that rule:

  1. After the close, run the 5-day swing replay on every Nifty 50 stock (pool: last 60 daily bars).
  2. Buy the 8 stocks with the most negative lean (only stocks below zero), budget / 8 each,
     at the next open.
  3. Sell at entry + 4 x ATR(14), or at a review (every 10 sessions) when the stock is no longer
     among the 16 most lean-sell stocks (sold at the next open). No stop-loss.
  4. Refill an empty slot at the next open with the best-ranked stock not already held.

The backtester runs that rule, or any variation of it, on past daily bars (or the next-session
time machine on 5-minute bars), and MAXO searches the settings you leave open for the most profit.

    python3 nse_strategy.py picks                          # today's Contrarian 8 list
    python3 nse_strategy.py backtest --days 180            # the rule on the last 180 days
    python3 nse_strategy.py backtest --days 365 --maxo     # let MAXO choose the open settings
    python3 nse_strategy.py backtest --days 90 --tf 5m --stocks RELIANCE,TCS,INFY --maxo

A backtest is past data, not a promise: settings that did best on one period usually do less
well on the next. Education and tooling, not investment advice.
"""

import argparse
import datetime
import gzip
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import nse_data  # noqa: E402
import nse_timemachine as tm  # noqa: E402

np = tm.np
NAN = float("nan")

# ---------------------------------------------------------------- the rule and its settings

CONTRARIAN8 = {"pick": "sell", "pool": 60, "slots": 8, "style": "review", "days": 10, "target": 4.0, "stop": 0.0}
INTRADAY_DEFAULTS = {"pick": "sell", "pool": 60, "slots": 3, "target": 1.0, "stop": 1.0}
KEEP_MULT = 2              # at a review, keep a holding while it ranks in the top KEEP_MULT x slots
SWING_DAYS = 5             # the swing replay's horizon, as in the app
BT_REPLAYS = 2000          # replays per stock-day in backtests (the research used 2,000)
PICK_REPLAYS = 10000       # replays for today's list (as the app's swing reading)
SEED = 19
SLIP = 0.0005              # 0.05 % slippage on every fill
EXIT_SLOT = 72             # intraday: square off at the close of the 3:15-3:20 PM bar

SPACE = {                  # what MAXO may choose from, per setting
    "pick": ["sell", "buy"],
    "pool": [60, 120, 250, 500],
    "slots": [3, 4, 5, 6, 8, 10, 12],
    "style": ["review", "hold"],
    "days": [3, 5, 7, 10, 15, 20, 30],
    "target": [0.0, 2.0, 3.0, 4.0, 6.0, 8.0],
    "stop": [0.0, 2.0, 3.0, 5.0],
}
SPACE_5M = {
    "pick": ["sell", "buy"],
    "slots": [1, 2, 3, 4, 5, 6, 8],
    "target": [0.0, 0.5, 1.0, 1.5, 2.0, 3.0],
    "stop": [0.0, 0.5, 1.0, 1.5, 2.0, 3.0],
}
ORDINAL = ("pool", "slots", "days", "target", "stop")

# Nifty 50 membership since December 2021, so "All Nifty 50" backtests only buy a stock while it
# was really in the index (otherwise today's winners are tested on the years before they joined).
FORMER = {  # symbol: (name, ISIN, tick)
    "IOC": ("Indian Oil Corporation Ltd.", "INE242A01010", 0.01),
    "SHREECEM": ("Shree Cement Ltd.", "INE070A01015", 5.0),
    "UPL": ("UPL Ltd.", "INE628A01036", 0.05),
    "DIVISLAB": ("Divi's Laboratories Ltd.", "INE361B01024", 0.05),
    "LTIM": ("LTIMindtree Ltd.", "INE214T01019", 0.5),
    "BPCL": ("Bharat Petroleum Corporation Ltd.", "INE029A01011", 0.05),
    "BRITANNIA": ("Britannia Industries Ltd.", "INE216A01030", 0.1),
    "HEROMOTOCO": ("Hero MotoCorp Ltd.", "INE158A01026", 0.5),
    "INDUSINDBK": ("IndusInd Bank Ltd.", "INE095A01012", 0.05),
    "WIPRO": ("Wipro Ltd.", "INE075A01022", 0.01),
}
MEMBERSHIP = {  # symbol: (first day in the index, first day out of it); None = open ended
    "IOC": (None, "2022-03-31"), "APOLLOHOSP": ("2022-03-31", None),
    "SHREECEM": (None, "2022-09-30"), "ADANIENT": ("2022-09-30", None),
    "LTIM": ("2023-07-13", "2024-09-30"),
    "UPL": (None, "2024-03-28"), "SHRIRAMFIN": ("2024-03-28", None),
    "DIVISLAB": (None, "2024-09-30"), "TRENT": ("2024-09-30", None), "BEL": ("2024-09-30", None),
    "BPCL": (None, "2025-03-28"), "BRITANNIA": (None, "2025-03-28"),
    "ETERNAL": ("2025-03-28", None), "JIOFIN": ("2025-03-28", None),
    "HEROMOTOCO": (None, "2025-09-30"), "INDUSINDBK": (None, "2025-09-30"),
    "INDIGO": ("2025-09-30", None), "MAXHEALTH": ("2025-09-30", None),
    "WIPRO": (None, "2026-09-30"), "BSE": ("2026-09-30", None),
}
MEMBERSHIP_FROM = "2021-12-01"   # before this date the list above is not complete


class StrategyError(Exception):
    pass


def need_numpy():
    if np is None:
        raise StrategyError("backtests and Contrarian 8 need NumPy (pip install numpy)")


# ---------------------------------------------------------------- Zerodha charges

def charges(buy_value, sell_value, same_day=False):
    """Zerodha's equity charges for one round trip. Delivery (CNC): no brokerage, STT 0.1 % on both
    sides, stamp 0.015 % on the buy, DP ₹15.93 on the sell. Intraday (MIS, or a CNC trade sold the
    same day): brokerage the lower of ₹20 and 0.03 % an order, STT 0.025 % on the sell, stamp 0.003 %."""
    if same_day:
        brok = min(20.0, 0.0003 * buy_value) + min(20.0, 0.0003 * sell_value)
        stt, stamp, dp = 0.00025 * sell_value, 0.00003 * buy_value, 0.0
    else:
        brok, dp = 0.0, 15.93
        stt, stamp = 0.001 * (buy_value + sell_value), 0.00015 * buy_value
    turnover = buy_value + sell_value
    exch, sebi = 0.0000297 * turnover, 0.000001 * turnover
    return brok + stt + stamp + dp + exch + sebi + 0.18 * (brok + exch + sebi)


# ---------------------------------------------------------------- daily data for many stocks

class Panel(object):
    """Daily bars of many stocks on one calendar (the Nifty 50 index's trading days)."""

    def __init__(self, dates, syms, names, ticks, O, H, L, C, member, idx_close):
        self.dates, self.syms, self.names, self.ticks = dates, syms, names, ticks
        self.O, self.H, self.L, self.C = O, H, L, C
        self.member, self.idx_close = member, idx_close
        self.T, self.N = C.shape
        pc = np.full_like(C, np.nan)
        pc[1:] = C[:-1]
        tr = np.fmax(H, pc) - np.fmin(L, pc)
        tr[np.isnan(pc)] = (H - L)[np.isnan(pc)]
        atr = np.full_like(C, np.nan)
        for t in range(13, self.T):            # ATR(14): the plain mean of the last 14 true ranges
            with np.errstate(invalid="ignore"):
                w = tr[t - 13:t + 1]
                cnt = np.sum(~np.isnan(w), 0)
                s = np.nansum(w, 0)
                atr[t] = np.where(cnt >= 10, s / np.maximum(cnt, 1), np.nan)
        self.ATR = atr
        self.lean = {}                         # pool -> (T, N) lean, NaN where unknown
        self._lists = None

    def index_of(self, iso):
        """First trading day on or after iso (or the last day)."""
        for i, d in enumerate(self.dates):
            if d >= iso:
                return i
        return self.T - 1

    def lists(self):
        if self._lists is None:
            self._lists = {k: getattr(self, k).tolist() for k in ("O", "H", "L", "C", "ATR")}
            self._lists["member"] = self.member.tolist()
        return self._lists


def former_entries():
    return [nse_data.make_entry(s, n, isin, tick) for s, (n, isin, tick) in FORMER.items()]


def member_mask(dates, syms, use_history):
    M = np.ones((len(dates), len(syms)), dtype=bool)
    if not use_history:
        return M
    D = np.array(dates)
    for j, s in enumerate(syms):
        a, b = MEMBERSHIP.get(s, (None, None))
        if s in FORMER and a is None and b is None:
            M[:, j] = False
        if a:
            M[:, j] &= D >= a
        if b:
            M[:, j] &= D < b
    return M


def load_panel(store, entries, index_entry, years=3, history=False, progress=None, now=None):
    """Daily bars for `entries` (plus the index for the calendar and the benchmark), corporate
    actions back-adjusted, today's bar dropped while the session is still running.
    history=True: `entries` is the whole Nifty 50 and the stocks that left it since Dec 2021 are added,
    with a mask of who was in the index on each day."""
    need_numpy()
    now = now or nse_data.ist_now()
    ents = list(entries)
    if history:
        have = {e["symbol"] for e in ents}
        ents += [e for e in former_entries() if e["symbol"] not in have]
    todo = [index_entry] + ents
    got, errors, done = {}, {}, [0]
    lock = threading.Lock()

    def one(ent):
        try:
            bars, _ = store.bars_daily(ent, years=years, now=now)
            got[ent["symbol"]] = bars
        except nse_data.DataError as e:
            errors[ent["symbol"]] = str(e)
        with lock:
            done[0] += 1
            if progress:
                progress(done[0], len(todo), ent["symbol"])
    with ThreadPoolExecutor(max_workers=nse_data.MAX_WORKERS) as ex:
        list(ex.map(one, todo))
    idx_rows = got.get(index_entry["symbol"]) or []
    if errors.get(index_entry["symbol"]) or len(idx_rows) < 30:
        days = sorted({nse_data.ist_date(b[0]).isoformat() for s in got for b in got[s]})
        idx_map = {}
    else:
        days = [nse_data.ist_date(b[0]).isoformat() for b in idx_rows]
        idx_map = {nse_data.ist_date(b[0]).isoformat(): b for b in idx_rows}
    today = now.date().isoformat()
    if days and days[-1] == today and nse_data.market_phase(now) != "closed":
        days = days[:-1]
    pos = {d: i for i, d in enumerate(days)}
    syms = [e["symbol"] for e in ents if e["symbol"] in got]
    T, N = len(days), len(syms)
    A = np.full((4, T, N), np.nan)
    for j, s in enumerate(syms):
        rows, _ = tm.adjust_corporate_actions(sorted(tuple(b) for b in got[s]))
        for b in rows:
            i = pos.get(nse_data.ist_date(b[0]).isoformat())
            if i is not None:
                A[:, i, j] = b[1:5]
    ic = np.array([idx_map[d][4] if d in idx_map else np.nan for d in days])
    byname = {e["symbol"]: e for e in ents}
    names = [byname[s].get("name", s) for s in syms]
    ticks = [float(byname[s].get("tick") or 0.05) for s in syms]
    P = Panel(days, syms, names, ticks, A[0], A[1], A[2], A[3], member_mask(days, syms, history), ic)
    P.errors = {k: v for k, v in errors.items() if k != index_entry["symbol"]}
    P.history = history
    return P


# ---------------------------------------------------------------- the lean, vectorised

def swing_leans(O, H, L, C, tick, pool, idx, replays=BT_REPLAYS, seed=SEED, days=SWING_DAYS):
    """tm.swing(...)['potentials']['lean'] for many days of one stock at once: the same draws, the same
    adaptive bracket (half the expected move, rounded to the tick), the same buy-side-first rule.
    idx: day indices; each day's replays use the `pool` daily bars that end on that day."""
    need_numpy()
    n = len(C)
    pc = np.full(n, np.nan)
    pc[1:] = C[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        R4 = np.stack([O / pc, H / pc, L / pc, C / pc], 1)
        lg = np.log(R4[:, 3])
    draws = np.random.default_rng(seed).integers(0, pool, size=(replays, days))
    idx = np.asarray(idx, dtype=int)
    out = np.full(len(idx), np.nan)
    batch = max(1, 640000 // (replays * days))
    ar = np.arange(pool)
    root = math.sqrt(days)
    for b0 in range(0, len(idx), batch):
        ts = idx[b0:b0 + batch]
        good = ts >= pool
        if not good.any():
            continue
        tg = ts[good]
        win = tg[:, None] - pool + 1 + ar
        W = R4[win]
        ok = np.isfinite(W).all(axis=(1, 2)) & np.isfinite(C[tg])
        if not ok.any():
            continue
        W = np.where(np.isfinite(W), W, 1.0)
        p0 = np.where(ok, C[tg], 1.0)
        G = W[:, draws]                                    # (days in batch, replays, days ahead, 4)
        closes = p0[:, None, None] * np.cumprod(G[..., 3], axis=2)
        prev = np.empty_like(closes)
        prev[:, :, 0] = p0[:, None]
        prev[:, :, 1:] = closes[:, :, :-1]
        sig = np.where(ok, np.nan_to_num(lg[win]).std(axis=1), 0.0) * root
        d = np.round(np.round(0.5 * sig * p0 / tick) * tick, 2)
        d = np.maximum(tick, d)
        up = prev * G[..., 1] >= (p0 + d)[:, None, None]
        dn = prev * G[..., 2] <= (p0 - d)[:, None, None]
        anyh = up | dn
        has = anyh.any(2)
        first = anyh.argmax(2)[..., None]
        u = np.take_along_axis(up, first, 2)[..., 0]
        w = np.take_along_axis(dn, first, 2)[..., 0]
        B = (has & u & ~w).mean(1)
        S = (has & w & ~u).mean(1)
        tot = B + S
        lean = np.where(tot > 0, B / np.where(tot > 0, tot, 1.0) - 0.5, 0.0)
        lean[~ok] = np.nan
        seg = out[b0:b0 + batch]
        seg[good] = lean
        out[b0:b0 + batch] = seg
    return out


class LeanCache(object):
    """Leans already computed, one small file per stock and setting, so a second backtest (or MAXO)
    only computes the days it has not seen."""
    _locks = {}
    _glock = threading.Lock()

    def __init__(self, cache_dir):
        self.dir = os.path.join(cache_dir, "leans")

    def _path(self, sym, key):
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in sym)
        return os.path.join(self.dir, "%s_%s.json.gz" % (safe, key))

    def _lock(self, p):
        with LeanCache._glock:
            return LeanCache._locks.setdefault(p, threading.Lock())

    def load(self, sym, key):
        p = self._path(sym, key)
        try:
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                return json.load(fh).get("v") or {}
        except (OSError, ValueError):
            return {}

    def save(self, sym, key, values):
        os.makedirs(self.dir, exist_ok=True)
        p = self._path(sym, key)
        with self._lock(p):
            tmp = p + ".tmp"
            with gzip.open(tmp, "wt", encoding="utf-8") as fh:
                json.dump({"v": values}, fh, separators=(",", ":"))
            os.replace(tmp, p)


def fill_leans(P, pool, t_from, t_to, cache=None, replays=BT_REPLAYS, seed=SEED, progress=None, now=None):
    """P.lean[pool][t, j] for t in [t_from, t_to], from the cache where possible."""
    need_numpy()
    if pool not in P.lean:
        P.lean[pool] = np.full((P.T, P.N), np.nan)
    M = P.lean[pool]
    key = "swing%d_L%d_R%d_s%d" % (SWING_DAYS, pool, replays, seed)
    today = (now or nse_data.ist_now()).date().isoformat()
    for j, s in enumerate(P.syms):
        have = cache.load(s, key) if cache else {}
        todo = []
        for t in range(max(0, t_from), t_to + 1):
            v = have.get(P.dates[t])
            if v is None:
                if not np.isnan(P.C[t, j]):
                    todo.append(t)
            else:
                M[t, j] = v
        if todo:
            vals = swing_leans(P.O[:, j], P.H[:, j], P.L[:, j], P.C[:, j], P.ticks[j], pool, todo, replays, seed)
            for t, v in zip(todo, vals):
                M[t, j] = v
                if cache is not None and not np.isnan(v) and P.dates[t] != today:
                    have[P.dates[t]] = round(float(v), 5)
            if cache is not None:
                cache.save(s, key, have)
        if progress:
            progress(j + 1, P.N, s)
    return M


# ---------------------------------------------------------------- the daily portfolio simulator

def _orders(P, pool, pick):
    """For each day: stock indices from the best pick to the worst, and the signed score (higher =
    better pick: -lean for 'sell', lean for 'buy')."""
    key = ("_ord", pool, pick)
    if key not in P.lean:
        L = P.lean[pool]
        sc = -L if pick == "sell" else L
        srt = np.argsort(np.where(np.isnan(sc), np.inf, -sc), axis=1, kind="stable")
        cnt = (~np.isnan(sc)).sum(1)
        orders = [srt[t, :cnt[t]].tolist() for t in range(P.T)]
        P.lean[key] = (orders, np.nan_to_num(sc, nan=-9.0).tolist())
    return P.lean[key]


def simulate(P, cfg, t0, t1, budget=100000.0, costs=True, slip=SLIP, detail=False):
    """Run the rule from the close of day t0 (first signals) to the close of day t1.
    cfg: pick ('sell' = buy the strongest lean-sell, 'buy' = the strongest lean-buy), pool (daily bars in
    the replay pool), slots (stocks held at once, budget / slots each), style ('review': every `days`
    sessions sell, at the next open, what fell out of the top 2 x slots; 'hold': sell at the close of the
    `days`-th session), target and stop in ATR(14) multiples (0 = none).
    Fills: buys at the next open, stop before target inside a bar, gaps through a level fill at the open,
    review sales at the next open. Equity is marked to market every close."""
    lists = P.lists()
    O, H, L, C, A, mem = lists["O"], lists["H"], lists["L"], lists["C"], lists["ATR"], lists["member"]
    orders, score = _orders(P, int(cfg["pool"]), cfg["pick"])
    K, Hd = int(cfg["slots"]), max(1, int(cfg["days"]))
    kt, ks = float(cfg.get("target") or 0), float(cfg.get("stop") or 0)
    review = cfg.get("style", "review") == "review"
    per_position = cfg.get("review_mode") == "position"
    keepn = KEEP_MULT * K
    size = budget / K
    pos, pending, trades = [], [], []
    realized, fees = 0.0, 0.0
    curve = []
    invested_sum = 0.0
    last_c = {}
    for t in range(t0, t1 + 1):
        Ot, Ht, Lt, Ct = O[t], H[t], L[t], C[t]
        for s in pending:
            o = Ot[s]
            if o != o:
                continue
            e = o * (1 + slip)
            q = int(size // e)
            if q < 1:
                continue
            a = A[t - 1][s] if t > 0 else NAN
            if a != a:
                a = 0.0
            pos.append([s, t, e, q, e - ks * a if ks and a else -1e18, e + kt * a if kt and a else 1e18, False])
        pending = []
        last = t == t1
        if review and per_position:
            keep = set(orders[t][:keepn])
        else:
            keep = set(orders[t][:keepn]) if review and (t - t0) % Hd == Hd - 1 else None
        nxt = []
        for p in pos:
            s, te, e, q, st, tg, flag = p
            o, h, lo, c = Ot[s], Ht[s], Lt[s], Ct[s]
            if c != c:
                nxt.append(p)
                continue
            last_c[s] = c
            ex = why = None
            if flag and o == o:
                ex, why = o, "review"
            elif te < t and o <= st:
                ex, why = o, "stop"
            elif te < t and o >= tg:
                ex, why = o, "target"
            elif lo <= st:
                ex, why = st, "stop"
            elif h >= tg:
                ex, why = tg, "target"
            elif not review and t - te + 1 >= Hd:
                ex, why = c, "time"
            if ex is None:
                if keep is not None and s not in keep and (not per_position or (t - te + 1) % Hd == 0):
                    p[6] = True
                nxt.append(p)
                continue
            bv, sv = q * e, q * ex * (1 - slip)
            fee = charges(bv, sv, te == t) if costs else 0.0
            pnl = sv - bv - fee
            realized += pnl
            fees += fee
            if detail:
                trades.append([te, s, round(e, 2), q, t, round(ex * (1 - slip), 2), why, round(pnl, 2), round(fee, 2)])
        pos = nxt
        unreal, inv = 0.0, 0.0
        for s, te, e, q, st, tg, flag in pos:
            c = Ct[s] if Ct[s] == Ct[s] else last_c.get(s, e)
            unreal += q * (c * (1 - slip) - e)
            inv += q * e
        invested_sum += inv
        curve.append(realized + unreal)
        if last:
            break
        free = K - sum(1 for p in pos if not p[6])
        if free > 0:
            held = {p[0] for p in pos}
            row, mrow = score[t], mem[t]
            for s in orders[t]:
                if free == 0 or row[s] <= 0:
                    break
                if s in held or not mrow[s]:
                    continue
                pending.append(s)
                free -= 1
    # still open at the end: valued at the last close less the charges to sell them
    open_fee = 0.0
    for s, te, e, q, st, tg, flag in pos:
        c = C[t1][s] if C[t1][s] == C[t1][s] else last_c.get(s, e)
        bv, sv = q * e, q * c * (1 - slip)
        fee = charges(bv, sv, te == t1) if costs else 0.0
        open_fee += fee
        if detail:
            trades.append([te, s, round(e, 2), q, None, round(c * (1 - slip), 2), "open", round(sv - bv - fee, 2), round(fee, 2)])
    pnl = (curve[-1] if curve else 0.0) - open_fee
    if curve:
        curve[-1] = pnl
    out = {"pnl": pnl, "fees": fees + open_fee}
    if detail:
        out["curve"] = curve
        out["trades"] = trades
        out["avg_invested"] = invested_sum / max(1, len(curve))
    return out


def stats(P, res, t0, t1, budget):
    """Summary numbers of a detailed simulate() result."""
    curve = res["curve"]
    eq = [budget + v for v in curve]
    peak, mdd, mdd_pct = budget, 0.0, 0.0
    for v in eq:
        peak = max(peak, v)
        if peak - v > mdd:
            mdd, mdd_pct = peak - v, (peak - v) / peak
    tr = res["trades"]
    closed = [x for x in tr if x[6] != "open"]
    wins = [x for x in closed if x[7] > 0]
    holds = [((x[4] if x[4] is not None else t1) - x[0] + 1) for x in tr]
    by = {}
    for x in closed:
        by[x[6]] = by.get(x[6], 0) + 1
    return {"pnl": round(res["pnl"], 2), "pnl_pct": round(100 * res["pnl"] / budget, 2),
            "final": round(budget + res["pnl"], 2), "max_dd": round(mdd, 2), "max_dd_pct": round(100 * mdd_pct, 2),
            "trades": len(tr), "closed": len(closed), "open": len(tr) - len(closed),
            "win_rate": round(len(wins) / len(closed), 4) if closed else None,
            "avg_win": round(sum(x[7] for x in wins) / len(wins), 2) if wins else None,
            "avg_loss": round(sum(x[7] for x in closed if x[7] <= 0) / max(1, len(closed) - len(wins)), 2) if len(closed) > len(wins) else None,
            "avg_hold": round(sum(holds) / len(holds), 1) if holds else None,
            "fees": round(res["fees"], 2), "exits": by,
            "avg_invested": round(res.get("avg_invested", 0.0), 2)}


def benchmarks(P, t0, t1, budget, symbols_mask=None, costs=True):
    """Nifty 50 buy & hold (index close to close) and equal-weight buy & hold of the stocks under test
    (bought at the first open, charges included), as equity curves in rupees of profit."""
    ic = P.idx_close
    nifty = None
    if ic is not None and len(ic) and not np.isnan(ic[t0]):
        base = ic[t0]
        nifty = [round(budget * (ic[t] / base - 1), 2) if not np.isnan(ic[t]) else None for t in range(t0, t1 + 1)]
    ew = None
    if t1 > t0:
        cols = [j for j in range(P.N) if not np.isnan(P.O[t0 + 1, j]) and P.member[t0, j]
                and (symbols_mask is None or symbols_mask[j])]
        if cols:
            size = budget / len(cols)
            q = {j: int(size // (P.O[t0 + 1, j] * (1 + SLIP))) for j in cols}
            cols = [j for j in cols if q[j] >= 1]
            buy = {j: q[j] * P.O[t0 + 1, j] * (1 + SLIP) for j in cols}
            fee_in = sum(charges(buy[j], buy[j]) for j in cols) / 2 if costs else 0.0
            ew, last = [0.0], {j: P.O[t0 + 1, j] for j in cols}
            for t in range(t0 + 1, t1 + 1):
                v = 0.0
                for j in cols:
                    c = P.C[t, j]
                    if not np.isnan(c):
                        last[j] = c
                    v += q[j] * last[j] * (1 - SLIP) - buy[j]
                ew.append(round(v - fee_in, 2))
            if costs:
                ew[-1] = round(ew[-1] - fee_in, 2)
    return {"nifty": nifty, "equal_weight": ew}


# ---------------------------------------------------------------- MAXO

def _key(cfg, keys):
    return tuple(cfg[k] for k in keys)


def _neighbours(cfg, open_keys, space):
    out = []
    for k in open_keys:
        if k not in ORDINAL:
            continue
        vals = space[k]
        try:
            j = vals.index(cfg[k])
        except ValueError:
            continue
        for jj in (j - 1, j + 1):
            if 0 <= jj < len(vals):
                c = dict(cfg)
                c[k] = vals[jj]
                out.append(c)
    return out


def maxo_search(evaluate, base, open_keys, space, stage_a, progress=None, budget_runs=1400, evaluate_starts=None):
    """Fill the open settings for the most profit. evaluate(cfg) -> pnl.
    Stage A: every combination of the open settings in `stage_a` (the rest at their base values).
    Stage B: the best 8 of A with every combination of the other open settings.
    Stage C: step each open setting up and down from the best until nothing improves.
    The winner is the best *robust* profit: half its own result, half its neighbouring settings' (one
    step up or down in any open number), so a lucky one-off spike does not win. With evaluate_starts
    (cfg -> results for the same rules started on a few different days), its own result is the average
    over those starts, so a setting that only worked from one start date does not win either."""
    keys = list(space)
    seen = {}
    runs = [0]

    def ev(cfg):
        k = _key(cfg, keys)
        if k not in seen:
            seen[k] = evaluate(cfg)
            runs[0] += 1
            if progress and runs[0] % 10 == 0:
                progress(runs[0])
        return seen[k]

    a_keys = [k for k in open_keys if k in stage_a]
    b_keys = [k for k in open_keys if k not in stage_a]
    combos = [dict(base)]
    for k in a_keys:
        combos = [dict(c, **{k: v}) for c in combos for v in space[k]]
    scored = [(ev(c), c) for c in combos]
    scored.sort(key=lambda x: -x[0])
    if b_keys:
        top = [c for _, c in scored[:8]]
        more = []
        for c0 in top:
            cs = [dict(c0)]
            for k in b_keys:
                cs = [dict(c, **{k: v}) for c in cs for v in space[k]]
            more += cs
        for c in more:
            if runs[0] >= budget_runs:
                break
            ev(c)
    best = max(((v, dict(zip(keys, k))) for k, v in seen.items()), key=lambda x: x[0])[1]
    for _ in range(4):
        improved = False
        for k in open_keys:
            vals = space[k]
            j = vals.index(best[k]) if best[k] in vals else None
            if j is None:
                continue
            for jj in (j - 1, j + 1) if k in ORDINAL else range(len(vals)):
                if 0 <= jj < len(vals) and jj != j and runs[0] < budget_runs:
                    c = dict(best, **{k: vals[jj]})
                    if ev(c) > ev(best) + 1e-9:
                        best, improved = c, True
        if not improved:
            break
    ranked = sorted(((v, dict(zip(keys, k))) for k, v in seen.items()), key=lambda x: -x[0])

    def robust(cfg):
        nb = [ev(c) for c in _neighbours(cfg, open_keys, space)]
        own = ev(cfg)
        if evaluate_starts is not None:
            many = [own] + list(evaluate_starts(cfg))
            own = sum(many) / len(many)
        if not nb:
            return own, own
        return 0.5 * own + 0.5 * sum(nb) / len(nb), min(nb + [own])
    cands = []
    for v, c in ranked[:20]:
        r, worst = robust(c)
        cands.append((r, v, worst, c))
    cands.sort(key=lambda x: (-x[0], -x[1]))
    r, v, worst, chosen = cands[0]
    alts = [{"settings": c, "pnl": round(pv, 2), "robust": round(rv, 2)} for rv, pv, w, c in cands[:6]]
    return {"settings": chosen, "pnl": v, "robust": r, "worst_neighbour": worst, "runs": runs[0], "alternatives": alts}


def run_maxo_daily(P, fixed, t0, t1, budget, costs=True, progress=None):
    open_keys = [k for k in SPACE if fixed.get(k) is None]
    base = dict(CONTRARIAN8)
    base.update({k: v for k, v in fixed.items() if v is not None and k in SPACE})
    evaluate = lambda c: simulate(P, c, t0, t1, budget, costs)["pnl"]  # noqa: E731
    later = [t0 + k for k in (2, 4, 6, 8) if t0 + k < t1 - 20]
    starts = (lambda c: [simulate(P, c, a, t1, budget, costs)["pnl"] for a in later]) if later else None
    return maxo_search(evaluate, base, open_keys, SPACE, ("pick", "pool", "style", "days", "slots"), progress,
                       evaluate_starts=starts)


# ---------------------------------------------------------------- 5-minute (intraday) backtests

class Intraday(object):
    """Per stock: full sessions as arrays and the next-session lean for each test day."""

    def __init__(self):
        self.dates = []          # test days (union), sorted
        self.syms, self.names, self.ticks = [], [], []
        self.day = {}            # sym -> {date: (open, highs[73], lows[73], close at the square-off)}
        self.score = {}          # (pool, sym) -> {date: (lean, bracket)}
        self.daily_close = {}    # sym -> {date: close} for the equal-weight benchmark


def _sessions_arrays(rows, now_utc, nbars=75):
    rows, _ = tm.adjust_corporate_actions(sorted(tuple(r) for r in rows))
    bars, _ = tm.parse_bars(rows, now_utc, tm.NSE)
    days = tm.split_sessions(bars)
    order = sorted(days)
    full = [d for d in order if len(days[d]) == nbars]
    X = np.array([[[days[d][i][k] for k in ("o", "h", "l", "c")] for i in range(nbars)] for d in full]) if full else np.zeros((0, nbars, 4))
    prev_close = {}
    for a, b in zip(order, order[1:]):
        if nbars - 1 in days[a]:
            prev_close[b] = days[a][nbars - 1]["c"]
    return full, X, prev_close


def next_session_leans(full, X, prev_close, test_dates, tick, pool=60, replays=BT_REPLAYS, seed=SEED, window=2):
    """The next-session time machine for each test day, using only the `pool` full sessions before it:
    the opening bar from the stock's own overnight gaps, every other bar from the same time of day
    (+-window bars), the adaptive bracket around the previous close. Returns {date: (lean, bracket)}.
    The same draws as tm.simulate_fast with this seed."""
    nb = X.shape[1]
    out = {}
    pos = {d: i for i, d in enumerate(full)}
    R = np.ones_like(X)
    with np.errstate(divide="ignore", invalid="ignore"):
        R[:, 1:, :] = X[:, 1:, :] / X[:, :-1, 3:4]
    gaps = np.full((len(full), 4), np.nan)
    for i, d in enumerate(full):
        pcl = prev_close.get(d)
        if pcl:
            gaps[i] = X[i, 0] / pcl
    idx = np.arange(0, nb)
    for d in test_dates:
        i = pos.get(d)
        pcl = prev_close.get(d)
        if i is None or i < pool or not pcl:
            continue
        sl = slice(i - pool, i)
        n = pool
        PH, PL, PC = R[sl, :, 1].T, R[sl, :, 2].T, R[sl, :, 3].T        # (bars, sessions)
        g = gaps[sl]
        g = g[np.isfinite(g).all(1)]
        if len(g) < 10:
            continue
        LG = np.log(PC)
        var = float(np.var(np.log(g[:, 3])))
        for b in range(1, nb):
            lo, hi = max(1, b - window), min(nb - 1, b + window)
            var += float(np.var(LG[lo:hi + 1]))
        dd, _ = tm.bracket_size("adaptive", pcl, tick, math.sqrt(var), [])
        rng = np.random.default_rng(seed)
        J = idx[None, :] + rng.integers(-window, window + 1, size=(replays, nb))
        np.clip(J, 1, nb - 1, out=J)
        S = rng.integers(0, n, size=(replays, nb))
        flat = J * n + S
        Hh = np.take(PH.ravel(), flat)
        Ll = np.take(PL.ravel(), flat)
        Cc = np.take(PC.ravel(), flat)
        gi = rng.integers(0, len(g), size=replays)
        Hh[:, 0], Ll[:, 0], Cc[:, 0] = g[gi, 1], g[gi, 2], g[gi, 3]
        closes = pcl * np.cumprod(Cc, axis=1)
        prev = np.empty_like(closes)
        prev[:, 0] = pcl
        prev[:, 1:] = closes[:, :-1]
        up = prev * Hh >= pcl + dd
        dn = prev * Ll <= pcl - dd
        anyh = up | dn
        has = anyh.any(1)
        first = anyh.argmax(1)
        rr = np.arange(replays)
        u, w = up[rr, first], dn[rr, first]
        B = float((has & u & ~w).mean())
        Sx = float((has & w & ~u).mean())
        out[d] = (B / (B + Sx) - 0.5 if B + Sx > 0 else 0.0, dd)
    return out


def load_intraday(store, entries, sessions_needed, test_from, test_to, pool=60, cache=None,
                  replays=BT_REPLAYS, seed=SEED, progress=None, now=None):
    need_numpy()
    now = now or nse_data.ist_now()
    now_utc = tm.parse_now(None)
    ID = Intraday()
    errors, raw, done = {}, {}, [0]
    lock = threading.Lock()

    def one(ent):
        try:
            bars, _ = store.bars_5m(ent, sessions=sessions_needed, now=now)
            raw[ent["symbol"]] = bars
        except nse_data.DataError as e:
            errors[ent["symbol"]] = str(e)
        with lock:
            done[0] += 1
            if progress:
                progress("data", done[0], len(entries), ent["symbol"])
    with ThreadPoolExecutor(max_workers=nse_data.MAX_WORKERS) as ex:
        list(ex.map(one, entries))
    alld = set()
    key = "next%d_R%d_s%d" % (pool, replays, seed)
    for k, ent in enumerate(entries):
        s = ent["symbol"]
        if s not in raw:
            continue
        full, X, prev_close = _sessions_arrays(raw[s], now_utc)
        tests = [d for d in full if test_from <= d <= test_to]
        if not tests:
            continue
        have = cache.load(s, key) if cache else {}
        todo = [d for d in tests if d not in have]
        if todo:
            got = next_session_leans(full, X, prev_close, todo, float(ent.get("tick") or 0.05), pool, replays, seed)
            for d, v in got.items():
                have[d] = [round(v[0], 5), v[1]]
            if cache is not None:
                cache.save(s, key, have)
        pos = {d: i for i, d in enumerate(full)}
        ID.syms.append(s)
        ID.names.append(ent.get("name", s))
        ID.ticks.append(float(ent.get("tick") or 0.05))
        ID.day[s] = {d: (float(X[pos[d], 0, 0]), X[pos[d], :EXIT_SLOT + 1, 1].tolist(), X[pos[d], :EXIT_SLOT + 1, 2].tolist(),
                         float(X[pos[d], EXIT_SLOT, 3])) for d in tests}
        ID.daily_close[s] = {d: float(X[pos[d], -1, 3]) for d in tests}
        ID.score[(pool, s)] = {d: tuple(have[d]) for d in tests if d in have}
        alld.update(tests)
        if progress:
            progress("model", k + 1, len(entries), s)
    ID.dates = sorted(alld)
    ID.errors = errors
    ID.pool = pool
    return ID


def _intraday_exit(o, highs, lows, close, dd, kt, ks):
    e = o * (1 + SLIP)
    tg = e + kt * dd if kt else None
    st = e - ks * dd if ks else None
    for h, lo in zip(highs, lows):
        if st is not None and lo <= st:
            return st, "stop"
        if tg is not None and h >= tg:
            return tg, "target"
    return close, "close"


def simulate_intraday(ID, cfg, budget=100000.0, costs=True, detail=False, dates=None):
    """Each day: buy the top `slots` stocks by the next-session reading (lean below zero for 'sell',
    above zero for 'buy') at the 9:15 open, budget / slots each; sell at the target or stop (in multiples
    of the time machine's bracket) or at 3:20 PM. Intraday charges."""
    pool, K = ID.pool, int(cfg["slots"])
    kt, ks = float(cfg.get("target") or 0), float(cfg.get("stop") or 0)
    sign = -1.0 if cfg["pick"] == "sell" else 1.0
    size = budget / K
    curve, trades, fees, total = [], [], 0.0, 0.0
    exit_cache = ID.__dict__.setdefault("_exits", {})
    for d in dates or ID.dates:
        cands = []
        for s in ID.syms:
            v = ID.score.get((pool, s), {}).get(d)
            if v is not None and d in ID.day[s] and sign * v[0] > 0:
                cands.append((sign * v[0], s, v[1]))
        cands.sort(key=lambda x: -x[0])
        day = 0.0
        for sc, s, dd in cands[:K]:
            o, highs, lows, close = ID.day[s][d]
            ck = (s, d, kt, ks)
            if ck not in exit_cache:
                exit_cache[ck] = _intraday_exit(o, highs, lows, close, dd, kt, ks)
            ex, why = exit_cache[ck]
            e = o * (1 + SLIP)
            q = int(size // e)
            if q < 1:
                continue
            bv, sv = q * e, q * ex * (1 - SLIP)
            fee = charges(bv, sv, True) if costs else 0.0
            pnl = sv - bv - fee
            day += pnl
            fees += fee
            if detail:
                trades.append([d, s, round(e, 2), q, d, round(ex * (1 - SLIP), 2), why, round(pnl, 2), round(fee, 2)])
        total += day
        curve.append(total)
    out = {"pnl": total, "fees": fees}
    if detail:
        out["curve"] = curve
        out["trades"] = trades
    return out


def run_maxo_intraday(ID, fixed, budget, costs=True, progress=None, dates=None):
    open_keys = [k for k in SPACE_5M if fixed.get(k) is None]
    base = dict(INTRADAY_DEFAULTS)
    base.update({k: v for k, v in fixed.items() if v is not None and k in SPACE_5M})
    base.pop("pool", None)
    evaluate = lambda c: simulate_intraday(ID, c, budget, costs, dates=dates)["pnl"]  # noqa: E731
    return maxo_search(evaluate, base, open_keys, SPACE_5M, tuple(SPACE_5M), progress, budget_runs=2000)


# ---------------------------------------------------------------- a whole backtest, as the app runs it

def _merge_settings(tf, settings):
    base = dict(CONTRARIAN8 if tf == "1d" else INTRADAY_DEFAULTS)
    space = SPACE if tf == "1d" else SPACE_5M
    fixed, filled = {}, {}
    for k in list(space) + (["pool"] if tf == "5m" else []):
        v = (settings or {}).get(k)
        if v in ("", "auto", None):
            fixed[k] = None
        else:
            fixed[k] = v if k in ("pick", "style") else float(v) if k in ("target", "stop") else int(v)
    for k, v in fixed.items():
        filled[k] = base.get(k) if v is None else v
    return fixed, filled


def _period(last_date, period):
    """(from, to) ISO dates. period: {"days": N} back from the last session, or {"from":..., "to":...}."""
    to = (period or {}).get("to") or last_date
    to = min(to, last_date)
    if (period or {}).get("from"):
        fr = period["from"]
    else:
        days = int((period or {}).get("days") or 180)
        fr = (datetime.date.fromisoformat(to) - datetime.timedelta(days=days)).isoformat()
    if fr >= to:
        raise StrategyError("the backtest period must end after it starts")
    return fr, to


def _years_for(fr, pool_max, now):
    span = (now.date() - datetime.date.fromisoformat(fr)).days
    return max(2, int(math.ceil((span + pool_max * 1.5 + 40) / 365.25)))


def _resolve_stocks(stocks, uni, resolve):
    if not stocks or stocks == "all":
        return list(uni["stocks"]), True
    out, seen = [], set()
    for s in stocks:
        ent = resolve(s)
        if ent["symbol"] not in seen and not ent.get("is_index"):
            out.append(ent)
            seen.add(ent["symbol"])
    if not out:
        raise StrategyError("choose at least one stock to backtest")
    return out, False


def backtest_portfolio(store, uni, params, resolve=None, progress=None, now=None):
    """The app's Backtest button and MAXO. params: tf ('1d' or '5m'), period, stocks ('all' or a list),
    budget, costs, settings (None / 'auto' = open), maxo (bool). progress(stage, done, total, text)."""
    need_numpy()
    now = now or nse_data.ist_now()
    resolve = resolve or (lambda s: nse_data.resolve(s))
    prog = progress or (lambda *a: None)
    t_start = time.time()
    tf = params.get("tf") or "1d"
    budget = float(params.get("budget") or 100000)
    if budget < 1000:
        raise StrategyError("the budget should be at least ₹1,000")
    costs = params.get("costs", True) is not False
    maxo = bool(params.get("maxo"))
    fixed, settings = _merge_settings(tf, params.get("settings"))
    entries, all50 = _resolve_stocks(params.get("stocks"), uni, resolve)
    cache = LeanCache(store.dir)
    notes = []
    if tf == "5m":
        return _backtest_intraday(store, uni, params, entries, all50, fixed, settings, budget, costs, maxo,
                                  cache, prog, now, t_start)
    # ---- daily
    pools = SPACE["pool"] if (maxo and fixed["pool"] is None) else [settings["pool"]]
    last_guess = now.date().isoformat()
    fr, to = _period(last_guess, params.get("period"))
    years = _years_for(fr, max(pools), now)
    history = all50 and fr >= MEMBERSHIP_FROM
    if all50 and fr < MEMBERSHIP_FROM:
        notes.append("Before Dec 2021 the test uses today's Nifty 50 list, which flatters the past: "
                     "stocks that joined later are tested on the years before they joined.")
    P = load_panel(store, entries, uni["index"], years=years, history=history,
                   progress=lambda d, t, s: prog("data", d, t, "Loading daily prices: %s" % s), now=now)
    if P.T < 30:
        raise StrategyError("not enough daily bars for a backtest")
    fr, to = _period(P.dates[-1], params.get("period"))
    t0 = P.index_of(fr)
    t1 = max(i for i, d in enumerate(P.dates) if d <= to)
    if t1 - t0 < 5:
        raise StrategyError("the period has fewer than 5 trading sessions")
    for k, L in enumerate(pools):
        fill_leans(P, L, max(0, t0 - 4), t1, cache=cache, now=now,
                   progress=lambda d, t, s, k=k, L=L: prog("model", k * P.N + d, len(pools) * P.N,
                                                         "Time machine on past days (pool %d): %s" % (L, s)))
    maxo_doc = None
    chosen = {k: "fixed" if fixed[k] is not None else "default" for k in fixed}
    if maxo:
        open_keys = [k for k in SPACE if fixed[k] is None]
        if open_keys:
            m = run_maxo_daily(P, fixed, t0, t1, budget, costs,
                               progress=lambda r: prog("maxo", r, 1400, "MAXO: %d combinations tried" % r))
            settings = dict(m["settings"])
            for k in open_keys:
                chosen[k] = "maxo"
            maxo_doc = {"runs": m["runs"], "robust": round(m["robust"], 2), "worst_neighbour": round(m["worst_neighbour"], 2),
                        "alternatives": m["alternatives"], "open": open_keys}
            if t1 - t0 >= 90:
                prog("check", 0, 1, "Reality check: choosing on the first two thirds only")
                split = t0 + (t1 - t0) * 2 // 3
                m2 = run_maxo_daily(P, fixed, t0, split, budget, costs)
                wf = simulate(P, m2["settings"], split, t1, budget, costs)["pnl"]
                same = simulate(P, settings, split, t1, budget, costs)["pnl"]
                ic = P.idx_close
                nif = budget * (ic[t1] / ic[split] - 1) if not np.isnan(ic[split]) and not np.isnan(ic[t1]) else None
                maxo_doc["reality"] = {"from": P.dates[split], "to": P.dates[t1], "settings": m2["settings"],
                                       "pnl": round(wf, 2), "full_period_pick_pnl": round(same, 2),
                                       "nifty": round(nif, 2) if nif is not None else None}
        else:
            notes.append("Every setting was already filled in, so MAXO had nothing to choose.")
    prog("final", 0, 1, "Final run")
    res = simulate(P, settings, t0, t1, budget, costs, detail=True)
    st = stats(P, res, t0, t1, budget)
    # the same rules started a few days earlier or later: how much of the result is the start date
    spread = sorted(simulate(P, settings, a, t1, budget, costs)["pnl"]
                    for a in range(max(0, t0 - 4), min(t1 - 5, t0 + 5) + 1))
    st["start_spread"] = {"low": round(spread[0], 2), "mid": round(spread[len(spread) // 2], 2),
                          "high": round(spread[-1], 2), "runs": len(spread)} if spread else None
    mask = None if all50 else [True] * P.N
    bm = benchmarks(P, t0, t1, budget, mask, costs)
    trades = [{"buy_date": P.dates[x[0]], "symbol": P.syms[x[1]], "buy": x[2], "qty": x[3],
               "sell_date": P.dates[x[4]] if x[4] is not None else None, "sell": x[5], "why": x[6],
               "pnl": x[7], "fees": x[8], "sessions": (x[4] if x[4] is not None else t1) - x[0] + 1}
              for x in res["trades"]]
    trades.sort(key=lambda r: (r["buy_date"], r["symbol"]))
    if P.errors:
        notes.append("No data for %s." % ", ".join(sorted(P.errors)))
    return {"kind": "portfolio_backtest", "tf": "1d", "from": P.dates[t0], "to": P.dates[t1],
            "sessions": t1 - t0 + 1, "stocks": "all" if all50 else [e["symbol"] for e in entries],
            "universe": len(P.syms), "point_in_time": bool(history), "budget": budget, "costs": costs,
            "settings": settings, "chosen": chosen, "stats": st,
            "curve": {"dates": P.dates[t0:t1 + 1], "strategy": [round(v, 2) for v in res["curve"]],
                      "nifty": bm["nifty"], "equal_weight": bm["equal_weight"]},
            "benchmarks": {"nifty": bm["nifty"][-1] if bm["nifty"] else None,
                           "equal_weight": bm["equal_weight"][-1] if bm["equal_weight"] else None},
            "trades": trades, "maxo": maxo_doc, "notes": notes, "replays": BT_REPLAYS, "seed": SEED,
            "seconds": round(time.time() - t_start, 1), "slippage": SLIP}


def _backtest_intraday(store, uni, params, entries, all50, fixed, settings, budget, costs, maxo, cache, prog, now, t_start):
    notes = []
    pool = int(settings.get("pool") or 60)
    if pool not in (40, 60, 90):
        pool = 60
    settings["pool"] = pool
    fr, to = _period(now.date().isoformat(), params.get("period"))
    span = (datetime.date.fromisoformat(to) - datetime.date.fromisoformat(fr)).days
    if span > 190:
        raise StrategyError("5-minute backtests go back up to 6 months; use the daily chart for longer periods")
    sessions_needed = pool + int(span * 0.72) + 15
    ID = load_intraday(store, entries, sessions_needed, fr, to, pool, cache,
                       progress=lambda stage, d, t, s: prog("data" if stage == "data" else "model", d, t,
                                                            ("Loading 5-minute bars: %s" if stage == "data" else "Time machine on past days: %s") % s),
                       now=now)
    if len(ID.dates) < 5:
        raise StrategyError("not enough 5-minute sessions in this period (the data may not go back that far)")
    chosen = {k: "fixed" if fixed.get(k) is not None else "default" for k in SPACE_5M}
    chosen["pool"] = "fixed" if fixed.get("pool") is not None else "default"
    maxo_doc = None
    if maxo:
        open_keys = [k for k in SPACE_5M if fixed.get(k) is None]
        if open_keys:
            m = run_maxo_intraday(ID, fixed, budget, costs, progress=lambda r: prog("maxo", r, 600, "MAXO: %d combinations tried" % r))
            settings.update(m["settings"])
            for k in open_keys:
                chosen[k] = "maxo"
            maxo_doc = {"runs": m["runs"], "robust": round(m["robust"], 2), "worst_neighbour": round(m["worst_neighbour"], 2),
                        "alternatives": m["alternatives"], "open": open_keys}
            if len(ID.dates) >= 45:
                split = len(ID.dates) * 2 // 3
                first, last = ID.dates[:split], ID.dates[split:]
                m2 = run_maxo_intraday(ID, fixed, budget, costs, dates=first)
                wf = simulate_intraday(ID, dict(settings, **m2["settings"]), budget, costs, dates=last)["pnl"]
                maxo_doc["reality"] = {"from": last[0], "to": last[-1], "settings": m2["settings"], "pnl": round(wf, 2),
                                       "full_period_pick_pnl": round(simulate_intraday(ID, settings, budget, costs, dates=last)["pnl"], 2),
                                       "nifty": None}
        else:
            notes.append("Every setting was already filled in, so MAXO had nothing to choose.")
    res = simulate_intraday(ID, settings, budget, costs, detail=True)
    curve = res["curve"]
    eq = [budget + v for v in curve]
    peak, mdd = budget, 0.0
    for v in eq:
        peak = max(peak, v)
        mdd = max(mdd, peak - v)
    tr = res["trades"]
    wins = [x for x in tr if x[7] > 0]
    by = {}
    for x in tr:
        by[x[6]] = by.get(x[6], 0) + 1
    st = {"pnl": round(res["pnl"], 2), "pnl_pct": round(100 * res["pnl"] / budget, 2), "final": round(budget + res["pnl"], 2),
          "max_dd": round(mdd, 2), "max_dd_pct": round(100 * mdd / max(peak, budget), 2), "trades": len(tr), "closed": len(tr),
          "open": 0, "win_rate": round(len(wins) / len(tr), 4) if tr else None,
          "avg_win": round(sum(x[7] for x in wins) / len(wins), 2) if wins else None,
          "avg_loss": round(sum(x[7] for x in tr if x[7] <= 0) / max(1, len(tr) - len(wins)), 2) if len(tr) > len(wins) else None,
          "avg_hold": 1.0 if tr else None, "fees": round(res["fees"], 2), "exits": by,
          "days_traded": len({x[0] for x in tr})}
    # benchmarks: the Nifty index on daily bars, equal weight from the 5-minute closes
    nifty = None
    try:
        ib, _ = store.bars_daily(uni["index"], now=now)
        im = {nse_data.ist_date(b[0]).isoformat(): b[4] for b in ib}
        prevs = [d for d in sorted(im) if d < ID.dates[0]]
        base = im[prevs[-1]] if prevs else None
        if base:
            lastv, nifty = None, []
            for d in ID.dates:
                lastv = im.get(d, lastv)
                nifty.append(round(budget * (lastv / base - 1), 2) if lastv else None)
    except nse_data.DataError:
        pass
    ew = None
    syms = [s for s in ID.syms if ID.dates[0] in ID.day[s]]
    if syms:
        size = budget / len(syms)
        q = {s: int(size // (ID.day[s][ID.dates[0]][0] * (1 + SLIP))) for s in syms}
        syms = [s for s in syms if q[s] >= 1]
        buy = {s: q[s] * ID.day[s][ID.dates[0]][0] * (1 + SLIP) for s in syms}
        fee = sum(charges(buy[s], buy[s]) for s in syms) / 2 if costs else 0.0
        last = {s: ID.day[s][ID.dates[0]][0] for s in syms}
        ew = []
        for d in ID.dates:
            v = 0.0
            for s in syms:
                last[s] = ID.daily_close[s].get(d, last[s])
                v += q[s] * last[s] * (1 - SLIP) - buy[s]
            ew.append(round(v - fee, 2))
        if costs and ew:
            ew[-1] = round(ew[-1] - fee, 2)
    trades = [{"buy_date": x[0], "symbol": x[1], "buy": x[2], "qty": x[3], "sell_date": x[4], "sell": x[5], "why": x[6],
               "pnl": x[7], "fees": x[8], "sessions": 1} for x in tr]
    if ID.errors:
        notes.append("No data for %s." % ", ".join(sorted(ID.errors)))
    return {"kind": "portfolio_backtest", "tf": "5m", "from": ID.dates[0], "to": ID.dates[-1], "sessions": len(ID.dates),
            "stocks": "all" if all50 else [e["symbol"] for e in entries], "universe": len(ID.syms), "point_in_time": False,
            "budget": budget, "costs": costs, "settings": settings, "chosen": chosen, "stats": st,
            "curve": {"dates": ID.dates, "strategy": [round(v, 2) for v in curve], "nifty": nifty, "equal_weight": ew},
            "benchmarks": {"nifty": nifty[-1] if nifty else None, "equal_weight": ew[-1] if ew else None},
            "trades": trades, "maxo": maxo_doc, "notes": notes, "replays": BT_REPLAYS, "seed": SEED,
            "seconds": round(time.time() - t_start, 1), "slippage": SLIP}


# ---------------------------------------------------------------- today's list and your holdings

def _next_weekdays(iso, n):
    d, out = datetime.date.fromisoformat(iso), []
    while len(out) < n:
        d += datetime.timedelta(days=1)
        if d.weekday() < 5:
            out.append(d.isoformat())
    return out


def todays_list(store, uni, settings, replays=PICK_REPLAYS, seed=SEED, progress=None, now=None):
    """The strategy's list after the last close: every Nifty 50 stock ranked by the pick reading,
    with the buy list (top `slots` on the right side of zero), the keep list (top 2 x slots), shares
    for one slot, and the target and stop if bought at about the last close."""
    need_numpy()
    now = now or nse_data.ist_now()
    s = dict(CONTRARIAN8)
    s.update({k: v for k, v in (settings or {}).items() if v is not None})
    pool, K = int(s["pool"]), int(s["slots"])
    budget = float(s.get("budget") or 100000)
    P = load_panel(store, uni["stocks"], uni["index"], years=max(3, int(pool * 1.6 / 250) + 1), history=False,
                   progress=(lambda d, t, sym: progress(d, t, sym)) if progress else None, now=now)
    t = P.T - 1
    rows = []
    for j, sym in enumerate(P.syms):
        if np.isnan(P.C[t, j]):
            continue
        lean = float(swing_leans(P.O[:, j], P.H[:, j], P.L[:, j], P.C[:, j], P.ticks[j], pool, [t], replays, seed)[0])
        if np.isnan(lean):
            continue
        c, a = float(P.C[t, j]), float(P.ATR[t, j]) if not np.isnan(P.ATR[t, j]) else None
        pc = P.C[t - 1, j] if t else np.nan
        rows.append({"symbol": sym, "name": P.names[j], "tick": P.ticks[j], "lean": round(lean, 4),
                     "score": round(-lean if s["pick"] == "sell" else lean, 4), "close": round(c, 2),
                     "change_pct": round(100 * (c / pc - 1), 2) if not np.isnan(pc) else None,
                     "atr": round(a, 2) if a else None})
    rows.sort(key=lambda r: -r["score"])
    slot = budget / K
    kt, ks = float(s.get("target") or 0), float(s.get("stop") or 0)
    for i, r in enumerate(rows):
        r["rank"] = i + 1
        r["action"] = "buy" if i < K and r["score"] > 0 else "keep" if i < KEEP_MULT * K else "sell"
        r["qty"] = int(slot // (r["close"] * (1 + SLIP)))
        r["target"] = round(r["close"] + kt * r["atr"], 2) if kt and r["atr"] else None
        r["stop"] = round(r["close"] - ks * r["atr"], 2) if ks and r["atr"] else None
    return {"kind": "strategy_list", "as_of": P.dates[t], "buy_on": _next_weekdays(P.dates[t], 1)[0],
            "settings": s, "slot": round(slot, 2), "replays": replays, "seed": seed, "rows": rows,
            "made_at": now.strftime("%Y-%m-%d %H:%M IST"), "errors": P.errors}


def review_dates(start, dates_past, style, days, upto_extra=40):
    """Review days (signal closes) of a 'review' strategy started at the close of `start`: every `days`
    sessions (the start counts as session 0). Past sessions from `dates_past`, future ones weekdays."""
    if style != "review" or not start:
        return []
    seq = [d for d in dates_past if d >= start]
    if not seq or seq[0] != start:
        seq = [start] + seq
    seq += _next_weekdays(seq[-1], upto_extra)
    return [seq[i] for i in range(days - 1, len(seq), days)]


def holdings_view(state, doc, highs_since, last_prices, dates_past):
    """Each holding with its rule status. state: {"settings", "start", "holdings"}; doc: the latest list;
    highs_since(sym, from_date) -> (high, low, first date the target was reached or None);
    last_prices: {sym: price}."""
    s = dict(CONTRARIAN8)
    s.update({k: v for k, v in (state.get("settings") or {}).items() if v is not None})
    K = int(s["slots"])
    rank = {r["symbol"]: r for r in (doc or {}).get("rows", [])}
    as_of = (doc or {}).get("as_of")
    reviews = review_dates(state.get("start"), dates_past, s["style"], int(s["days"]))
    next_review = next((d for d in reviews if not as_of or d >= as_of), None)
    review_today = bool(as_of and as_of in reviews)
    out = []
    for h in state.get("holdings", []):
        sym = h["symbol"]
        px = last_prices.get(sym)
        r = rank.get(sym)
        hi, lo, hit_t, hit_s = highs_since(sym, h["date"], h.get("target"), h.get("stop"))
        status, tone = "Hold", "hold"
        if hit_t:
            status, tone = "Target reached on %s: sell (a GTT at the target sells it for you)" % hit_t, "sell"
        elif hit_s:
            status, tone = "Stop reached on %s: sell" % hit_s, "sell"
        elif s["style"] == "review" and review_today and (not r or r["rank"] > KEEP_MULT * K):
            status, tone = "Review: no longer in the top %d, sell at the next open" % (KEEP_MULT * K), "sell"
        elif s["style"] == "hold":
            held = [d for d in dates_past if d >= h["date"]]
            left = int(s["days"]) - len(held)
            if left <= 0:
                status, tone = "Held %d sessions: sell" % len(held), "sell"
            else:
                status = "Hold %d more session%s" % (left, "" if left == 1 else "s")
        out.append(dict(h, last=px, pnl=round((px - h["price"]) * h["qty"], 2) if px else None,
                        pnl_pct=round(100 * (px / h["price"] - 1), 2) if px else None,
                        rank=r["rank"] if r else None, status=status, tone=tone, high_since=hi))
    invested = sum(h["price"] * h["qty"] for h in state.get("holdings", []))
    return {"holdings": out, "next_review": next_review, "review_today": review_today, "reviews": reviews[:8],
            "invested": round(invested, 2), "free_slots": max(0, K - len(out)),
            "cash": round(float(s.get("budget") or 100000) - invested, 2)}


# ---------------------------------------------------------------- command line

def _print_backtest(doc):
    st, s = doc["stats"], doc["settings"]
    pick = "the strongest lean-sell (contrarian)" if s["pick"] == "sell" else "the strongest lean-buy"
    print("Backtest %s to %s (%d sessions, %s chart), budget ₹%s" % (doc["from"], doc["to"], doc["sessions"],
          "daily" if doc["tf"] == "1d" else "5-minute", format(int(doc["budget"]), ",")))
    if doc["tf"] == "1d":
        print("Rule: buy %s, %d at a time, pool %d days, %s %d sessions, target %s, stop %s" % (
            pick, s["slots"], s["pool"], "review every" if s["style"] == "review" else "hold",
            s["days"], ("%g x ATR" % s["target"]) if s["target"] else "none", ("%g x ATR" % s["stop"]) if s["stop"] else "none"))
    else:
        print("Rule: each day buy %s, %d stocks, target %s, stop %s (x the bracket), out by 3:20 PM" % (
            pick, s["slots"], ("%g" % s["target"]) if s["target"] else "none", ("%g" % s["stop"]) if s["stop"] else "none"))
    print("Net profit  %+.0f (%+.1f %%)   max drawdown %.0f   trades %d   win rate %s   charges %.0f" % (
        st["pnl"], st["pnl_pct"], st["max_dd"], st["trades"],
        "%.0f %%" % (100 * st["win_rate"]) if st["win_rate"] is not None else "-", st["fees"]))
    b = doc["benchmarks"]
    print("Nifty 50 buy & hold %s   equal-weight buy & hold %s" % (
        "%+.0f" % b["nifty"] if b["nifty"] is not None else "-", "%+.0f" % b["equal_weight"] if b["equal_weight"] is not None else "-"))
    m = doc.get("maxo")
    if m:
        print("MAXO tried %d combinations; chose %s" % (m["runs"], ", ".join("%s=%s" % (k, s[k]) for k in m["open"])))
        if m.get("reality"):
            r = m["reality"]
            print("Reality check: chosen on the first 2/3 only, the last 1/3 (%s to %s) made %+.0f" % (r["from"], r["to"], r["pnl"]))
    for n in doc.get("notes", []):
        print("Note: " + n)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Contrarian 8 and the portfolio backtester")
    sub = ap.add_subparsers(dest="cmd")
    p1 = sub.add_parser("picks", help="today's list")
    p1.add_argument("--budget", type=float, default=100000)
    p2 = sub.add_parser("backtest", help="backtest the rule (or MAXO)")
    p2.add_argument("--days", type=int, default=180)
    p2.add_argument("--tf", choices=("1d", "5m"), default="1d")
    p2.add_argument("--stocks", default="all", help="all, or a comma-separated list")
    p2.add_argument("--budget", type=float, default=100000)
    p2.add_argument("--maxo", action="store_true", help="let MAXO choose every setting you do not give")
    for k in ("pick", "pool", "slots", "style", "days-held", "target", "stop"):
        p2.add_argument("--" + k)
    p2.add_argument("--json", help="write the full result here")
    a = ap.parse_args(argv)
    store = nse_data.BarStore()
    uni = nse_data.load_universe()
    if a.cmd == "picks":
        doc = todays_list(store, uni, {"budget": a.budget})
        print("Contrarian 8 after the close of %s (buy at the open on %s), ₹%s a slot:" % (
            doc["as_of"], doc["buy_on"], format(int(doc["slot"]), ",")))
        for r in doc["rows"][:16]:
            print("  %2d  %-11s lean %+.3f  close %10.2f  qty %4d  target %s  %s" % (
                r["rank"], r["symbol"], r["lean"], r["close"], r["qty"], r["target"], r["action"].upper()))
        return 0
    if a.cmd == "backtest":
        settings = {"pick": a.pick, "pool": a.pool, "slots": a.slots, "style": a.style, "days": getattr(a, "days_held"),
                    "target": a.target, "stop": a.stop}
        if not a.maxo:
            settings = {k: v for k, v in settings.items() if v is not None}
        stocks = "all" if a.stocks == "all" else [x.strip() for x in a.stocks.split(",") if x.strip()]
        tty = sys.stderr.isatty()
        doc = backtest_portfolio(store, uni, {"tf": a.tf, "period": {"days": a.days}, "stocks": stocks,
                                              "budget": a.budget, "settings": settings, "maxo": a.maxo},
                                 progress=(lambda st, d, t, txt: sys.stderr.write("\r%-70s" % txt[:70])) if tty else None)
        if tty:
            sys.stderr.write("\r" + " " * 72 + "\r")
        _print_backtest(doc)
        if a.json:
            with open(a.json, "w", encoding="utf-8") as fh:
                json.dump(doc, fh, indent=1)
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (StrategyError, tm.TMError, nse_data.DataError) as e:
        sys.stderr.write("error: %s\n" % e)
        sys.exit(2)
