#!/usr/bin/env python3
"""Backtest the bot's exact live rules on past data, with the bot's own code.

The bot's open and close phases (bot/paper_bot.py) run day by day over history: orders queued at a close
fill at the next day's open (the live bot fills at about 9:40 AM), resting target sells fill at the target
or at a gap open above it, every 20 sessions the review sells what fell out of the top 2 x slots, each buy
aims for Rs 7,500 (whole shares, Rs 6,000-9,500), slots = account value / 7,500 (at most 20), Zerodha
delivery charges on every order. Point-in-time Nifty 50 membership: only stocks in the index that day can
be bought.

    python3 research/backtest_live.py                 # writes research/results.json
    python3 research/backtest_live.py --years 6 --cache ~/.cache/live-portfolio

Data: Upstox daily bars through the engine (6 years, about a minute the first time); the 5-day swing leans
are cached under --cache/leans (computing them all the first time takes a while on 2 cores).
"""
import argparse
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "bot"))
sys.path.insert(0, os.path.join(ROOT, "engine"))

import numpy as np  # noqa: E402
import paper_bot as pb  # noqa: E402
import nse_data  # noqa: E402
import nse_strategy as ns  # noqa: E402

pb.LIVE_FALLBACK = None


def load(years, cache):
    uni = nse_data.load_universe()
    store = nse_data.BarStore(cache_dir=os.path.join(cache, "bars"))
    P = ns.load_panel(store, uni["stocks"], uni["index"], years=years, history=True)
    ns.fill_leans(P, int(pb.SETTINGS["pool"]), 0, P.T - 1, ns.LeanCache(cache), pb.REPLAYS, pb.SEED)
    return P


def run(P, t0, t1, deposit=100000.0):
    """The bot from the close of day t0 (the first queue) to the close of day t1."""
    L = P.lean[int(pb.SETTINGS["pool"])]
    st = pb.new_state(start=P.dates[min(t0 + 1, t1)], anchor=P.dates[t0])
    pb.apply_deposits(st, [{"id": "start", "amount": deposit}])
    st["last_close"] = P.dates[t0 - 1]
    ticks = {s: P.ticks[j] for j, s in enumerate(P.syms)}
    curve, trades = [], []
    nifty0 = P.idx_close[t0]
    for t in range(t0, t1 + 1):
        day = P.dates[t]
        members = {s for j, s in enumerate(P.syms) if P.member[t, j]}
        if t > t0:
            o = {s: float(P.O[t, j]) for j, s in enumerate(P.syms) if P.O[t, j] == P.O[t, j]}

            def quote(sym, _o=o):
                px = _o.get(sym)
                return (px, px, px) if px else None
            orders, _ = pb.open_phase(st, day, quote, lambda d, _t=t: _held(P, d, _t), members, ticks)
            trades += [x for x in orders if x["side"] == "SELL"]
        idx = {s: j for j, s in enumerate(P.syms)}

        def bar(sym, _t=t, _idx=idx):
            j = _idx.get(sym)
            if j is None or P.C[_t, j] != P.C[_t, j]:
                return None
            return (float(P.O[_t, j]), float(P.H[_t, j]), float(P.L[_t, j]), float(P.C[_t, j]))
        rows = []
        for j, s in enumerate(P.syms):
            lv, c = L[t, j], P.C[t, j]
            if lv == lv and c == c:
                a = P.ATR[t, j]
                rows.append({"sym": s, "lean": round(float(lv), 6), "_l": float(lv),
                             "atr": round(float(a), 2) if a == a else None, "close": round(float(c), 2)})
        rows.sort(key=lambda r: r["_l"])
        for r in rows:
            del r["_l"]
        orders, _, snap = pb.close_phase(st, day, bar, rows, t - t0, lambda d, _t=t: _held(P, d, _t), members,
                                         False, float(P.idx_close[t]))
        trades += [x for x in orders if x["side"] == "SELL"]
        curve.append((day, snap["equity"], deposit * P.idx_close[t] / nifty0))
    # what is still held, valued at the last close less the charges to sell it
    open_fee = sum(pb.sell_charges(p["qty"] * float(P.C[t1, P.syms.index(p["sym"])])) for p in st["positions"])
    final = curve[-1][1] - open_fee
    eq = np.array([c[1] for c in curve])
    peak = np.maximum.accumulate(eq)
    dd = float(np.max(peak - eq))
    held = [x["held"] for x in trades]
    wins = sum(1 for x in trades if x["pnl"] > 0)
    why = {}
    for x in trades:
        why[x["why"]] = why.get(x["why"], 0) + 1
    vals = [x["value"] for x in trades]
    return {"from": P.dates[t0], "to": P.dates[t1], "sessions": t1 - t0, "pnl": round(final - deposit, 2),
            "pct": round(100 * (final / deposit - 1), 2),
            "nifty": round(deposit * (P.idx_close[t1] / nifty0 - 1), 2),
            "nifty_pct": round(100 * (P.idx_close[t1] / nifty0 - 1), 2),
            "max_dd": round(dd, 2), "max_dd_pct": round(100 * float(np.max((peak - eq) / peak)), 2),
            "trades": len(trades), "win_rate": round(100 * wins / len(trades), 1) if trades else None,
            "avg_hold": round(float(np.mean(held)), 1) if held else None, "exits": why,
            "fees": round(st["fees"] + open_fee, 2), "open_positions": len(st["positions"]),
            "median_buy": round(float(np.median(vals)), 2) if vals else None,
            "curve": curve}


def _held(P, bought, t):
    i = P.dates.index(bought) if bought in P.dates else t
    return t - i + 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--years", type=int, default=6)
    ap.add_argument("--cache", default=os.path.join(os.path.expanduser("~"), ".cache", "live-portfolio"))
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    a = ap.parse_args(argv)
    P = load(a.years, a.cache)
    T = P.T - 1
    while T > 0 and np.isnan(P.C[T][P.member[T]]).mean() > 0.1:   # the last day's bars not out for every stock yet
        T -= 1
    first = next(t for t in range(P.T) if np.isfinite(P.lean[int(pb.SETTINGS["pool"])][t]).sum() >= 40)
    windows = {"5Y": 1240, "3Y": 745, "2Y": 497, "1Y": 248, "180 days": 124, "90 days": 62}
    out = {"made": datetime.date.today().isoformat(), "data_to": P.dates[T], "settings": pb.SETTINGS,
           "sizing": {"target": pb.TARGET_VALUE, "band": list(pb.BAND), "max_slots": pb.MAX_SLOTS},
           "windows": {}, "rolling_1y": None}
    for name, n in windows.items():
        t0 = max(first, T - n)
        r = run(P, t0, T)
        if name != "5Y":
            r.pop("curve")
        out["windows"][name] = r
        print("%-9s %s..%s  P&L %+10.0f (%+6.2f%%)  Nifty %+9.0f  maxDD %6.0f  trades %4d  win %5s%%  fees %6.0f"
              % (name, r["from"], r["to"], r["pnl"], r["pct"], r["nifty"], r["max_dd"], r["trades"],
                 r["win_rate"], r["fees"]))
    # every 1-year window starting each 20 sessions over the 5 years
    res = []
    for t0 in range(max(first, T - 1240), T - 248 + 1, 20):
        r = run(P, t0, t0 + 248)
        res.append((r["from"], r["pnl"], r["nifty"]))
    pn = np.array([x[1] for x in res])
    nf = np.array([x[2] for x in res])
    out["rolling_1y"] = {"windows": len(res), "median": round(float(np.median(pn)), 2),
                         "worst": round(float(pn.min()), 2), "best": round(float(pn.max()), 2),
                         "losing_pct": round(100 * float(np.mean(pn < 0)), 1),
                         "beat_nifty_pct": round(100 * float(np.mean(pn > nf)), 1),
                         "nifty_median": round(float(np.median(nf)), 2),
                         "each": [[a, round(b, 2), round(c, 2)] for a, b, c in res]}
    print("rolling 1Y: %d windows, median %+.0f, worst %+.0f, losing %.0f%%, beat Nifty %.0f%% (Nifty median %+.0f)"
          % (len(res), out["rolling_1y"]["median"], out["rolling_1y"]["worst"], out["rolling_1y"]["losing_pct"],
             out["rolling_1y"]["beat_nifty_pct"], out["rolling_1y"]["nifty_median"]))
    c = out["windows"]["5Y"]["curve"]
    out["windows"]["5Y"]["curve"] = [[d, round(e, 2), round(n, 2)] for d, e, n in c]
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print("wrote", a.out)
    return out


if __name__ == "__main__":
    main()
