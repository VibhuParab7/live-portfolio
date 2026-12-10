#!/usr/bin/env python3
"""live-portfolio: the NSE Predictor's MAXO settings, traded on paper money.

A scheduled task runs this twice every NSE trading day:

  9:40 AM IST   the orders queued at the last close are filled at the live price (TradingView),
                and resting target sells are checked against the day's open and high so far
  3:40 PM IST   resting target sells are checked against the day's high, the time machine ranks all
                Nifty 50 stocks from the day's close, and the next morning's orders are queued

The rules are the backtested ones (vibhu-nse-predictor-skill, MAXO over 5 years):
  pick 'sell'     buy the stocks whose 5-day swing replay leans hardest to the sell side (contrarian)
  pool 120        each replay draws from the stock's last 120 daily bars (2,000 replays, seed 19)
  review 20       every 20 sessions, sell what is no longer in the top 2 x slots
  target +6 ATR   a resting sell at the entry plus 6 x ATR(14); no stop
  sizing          each buy aims for ₹7,500 (whole shares, ₹6,000-9,500), so ₹1 lakh holds 13 stocks;
                  slots = account value / 7,500, at most 20
  charges         Zerodha delivery: STT 0.1 % a side, stamp 0.015 % on buys, DP ₹15.93 a sale,
                  exchange 0.00297 %, SEBI 0.0001 %, GST 18 %

Paper only: there is no broker in here and no real order can be placed.

    python3 bot/paper_bot.py init                       a new account (JSON) for the database
    python3 bot/paper_bot.py prepare run/db.json        what this run will do, and the quotes it needs
    python3 bot/paper_bot.py run run/db.json run/q1.json [run/q2.json]
                                                        do it: writes run/out.json (the database writes
                                                        and the message) and prints the message
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ENGINE = os.path.join(ROOT, "engine")
if ENGINE not in sys.path:
    sys.path.insert(0, ENGINE)

VERSION = "1.0.0"
IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))

SETTINGS = {"name": "MAXO 5Y", "pick": "sell", "pool": 120, "style": "review", "days": 20,
            "target": 6.0, "stop": 0.0}
TARGET_VALUE = 7500.0          # each buy aims for this many rupees
BAND = (6000.0, 9500.0)        # and is never outside this range
MAX_SLOTS = 20                 # more money than 20 x 7,500 waits as cash
KEEP_MULT = 2                  # at a review, keep what still ranks in the top 2 x slots
SLIP = 0.0005                  # market orders fill 0.05 % worse than the quote
REPLAYS, SEED, SWING_DAYS = 2000, 19, 5
START = "2026-12-14"           # the first day the bot trades
ANCHOR = "2026-12-11"          # the close the first signals come from (session 0 for the reviews)
HOLIDAYS = {"2026-12-25", "2027-01-26"}   # NSE trading holidays known so far (the data decides too)
OPEN_MIN, CLOSE_MIN = 9 * 60 + 15, 15 * 60 + 30
SANE = (0.75, 1.33)            # a live price this far from the last close is not trusted alone
FEE_BUFFER = 0.0015            # buy charges are about 0.12 % of the value
MAX_ORDERS_PER_DAY = 40
BLOCKED = set()                # symbols the bot must never buy
TOP_N = 15                     # ranks kept in each close's log for the app


class BotError(Exception):
    pass


# ---------------------------------------------------------------- money

def inr(x, dec=0):
    """Indian grouping: 1,00,000."""
    neg = x < 0
    x = abs(float(x))
    s = ("%." + str(dec) + "f") % x
    whole, _, frac = s.partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        whole = ",".join(parts + [tail])
    return ("-" if neg else "") + whole + ("." + frac if frac else "")


def r2(x):
    return round(float(x) + 0.0, 2)


def _exch_sebi(v):
    exch, sebi = 0.0000297 * v, 0.000001 * v
    return exch + sebi + 0.18 * (exch + sebi)


def buy_charges(value):
    """Zerodha delivery (CNC) buy: STT 0.1 %, stamp 0.015 %, exchange, SEBI and GST on them."""
    return r2(0.001 * value + 0.00015 * value + _exch_sebi(value))


def sell_charges(value):
    """Zerodha delivery (CNC) sale: STT 0.1 %, DP ₹15.93 (₹13.50 + GST), exchange, SEBI, GST."""
    return r2(0.001 * value + 15.93 + _exch_sebi(value))


def charge_parts(value, side):
    """The same charges itemised, for the app's P&L page."""
    exch, sebi = 0.0000297 * value, 0.000001 * value
    out = {"stt": 0.001 * value, "exchange": exch, "sebi": sebi, "gst": 0.18 * (exch + sebi)}
    if side == "BUY":
        out["stamp"] = 0.00015 * value
    else:
        out["dp"] = 15.93
    return {k: r2(v) for k, v in out.items()}


def _tick_up(px, tick):
    return r2(math.ceil(round(px / tick, 6)) * tick)


def _tick_down(px, tick):
    return r2(math.floor(round(px / tick, 6)) * tick)


def buy_price(quote, tick=0.05):
    """A market buy fills a little above the quote, on the exchange's price step."""
    return _tick_up(quote * (1 + SLIP), tick)


def sell_price(quote, tick=0.05):
    return _tick_down(quote * (1 - SLIP), tick)


def shares_for(price, cash=None):
    """Whole shares worth as close to ₹7,500 as possible, inside ₹6,000-9,500 and within cash
    (charges included). 0 when no whole number of shares fits."""
    if not price or price <= 0:
        return 0
    lo, hi = BAND
    best = 0
    for q in sorted({max(1, int(TARGET_VALUE // price)), max(1, int(math.ceil(TARGET_VALUE / price)))}):
        v = q * price
        if lo <= v <= hi and (cash is None or v * (1 + FEE_BUFFER) <= cash):
            if not best or abs(v - TARGET_VALUE) < abs(best * price - TARGET_VALUE):
                best = q
    if not best and cash is not None:
        q = int(min(cash / (1 + FEE_BUFFER), hi) // price)
        if q >= 1 and q * price >= lo:
            best = q
    return best


# ---------------------------------------------------------------- the account

def _prev_weekday(iso):
    d = datetime.date.fromisoformat(iso) - datetime.timedelta(days=1)
    while d.weekday() >= 5:
        d -= datetime.timedelta(days=1)
    return d.isoformat()


def new_state(start=START, anchor=ANCHOR):
    s = {"version": 1, "bot": VERSION, "paper": True, "start": start, "anchor": anchor,
         "settings": dict(SETTINGS, target_value=TARGET_VALUE, band=list(BAND), max_slots=MAX_SLOTS),
         "cash": 0.0, "deposited": 0.0, "deposits_applied": [],
         "positions": [], "queue": {"made": "", "buy": [], "sell": []},
         "last_close": _prev_weekday(anchor), "last_open": "", "sessions": 0, "slots": 0,
         "realized": 0.0, "fees": 0.0, "closed": 0, "wins": 0, "orders": 0, "updated": ""}
    s["check"] = checksum(s)
    return s


def _canon(x):
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if isinstance(x, (int, float)):
        f = float(x)
        if math.isnan(f) or math.isinf(f):
            return None
        return int(f) if f.is_integer() else round(f, 6)
    if isinstance(x, dict):
        return {str(k): _canon(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    return x


def checksum(state):
    """12 hex characters over the state without its own check: catches a state that was copied wrong
    between the database and this script. Numbers are compared by value (100000.0 == 100000)."""
    body = _canon({k: v for k, v in state.items() if k != "check"})
    blob = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("ascii")).hexdigest()[:12]


def verify_state(state):
    need = ("cash", "deposited", "deposits_applied", "positions", "queue", "last_close", "last_open",
            "sessions", "start", "anchor")
    miss = [k for k in need if k not in state]
    if miss:
        raise BotError("the account state is missing %s" % ", ".join(miss))
    if state.get("check") != checksum(state):
        raise BotError("the account state does not match its check (%s): it was copied wrong. Copy the "
                       "data of desk/state again, exactly as stored, and run once more."
                       % state.get("check"))
    for p in state["positions"]:
        if not (p.get("sym") and int(p.get("qty") or 0) > 0 and float(p.get("price") or 0) > 0):
            raise BotError("a position in the state is malformed: %r" % (p,))
    return state


def seal(state, now):
    state["updated"] = now.astimezone(IST).isoformat(timespec="seconds")
    state["bot"] = VERSION
    state["check"] = checksum(state)
    return state


def apply_deposits(state, deposits):
    """Add money the app recorded (deposits/<id>: {amount}) that the bot has not counted yet."""
    done = set(state["deposits_applied"])
    out = []
    for d in deposits or []:
        did = str((d or {}).get("id") or "").strip()
        try:
            amt = float((d or {}).get("amount"))
        except (TypeError, ValueError):
            continue
        if not did or did in done or math.isnan(amt) or not (0 < amt <= 1e9):
            continue
        amt = r2(amt)
        state["cash"] = r2(state["cash"] + amt)
        state["deposited"] = r2(state["deposited"] + amt)
        state["deposits_applied"].append(did)
        done.add(did)
        out.append({"id": did, "amount": amt})
    return out


def find(state, sym):
    for p in state["positions"]:
        if p["sym"] == sym:
            return p
    return None


def risk_check(state, side, sym, qty, px, universe, day_orders):
    """The pre-trade gate (after trader-risk's check.py): every order passes it or is blocked with reasons."""
    why = []
    value = qty * px
    if not state.get("paper", True):
        why.append("not a paper account")
    if qty < 1:
        why.append("size: no whole number of shares fits ₹6,000-9,500")
    if day_orders >= MAX_ORDERS_PER_DAY:
        why.append("daily limit: %d orders already today" % day_orders)
    if side == "BUY":
        if sym in BLOCKED:
            why.append("on the blocked list")
        if universe is not None and sym not in universe:
            why.append("not in the Nifty 50")
        if find(state, sym):
            why.append("already held")
        if qty >= 1 and not (BAND[0] <= value <= BAND[1]):
            why.append("size: ₹%s is outside ₹6,000-9,500" % inr(value))
        if qty >= 1 and value + buy_charges(value) > state["cash"] + 1e-6:
            why.append("cash: needs ₹%s, has ₹%s" % (inr(value + buy_charges(value)), inr(state["cash"])))
        if len(state["positions"]) >= max(0, int(state.get("slots") or 0)):
            why.append("slots: %d of %d already held" % (len(state["positions"]), int(state.get("slots") or 0)))
    else:
        p = find(state, sym)
        if not p or qty > p["qty"]:
            why.append("short: selling more than held")
    return why


def _buy(state, sym, qty, px, day, atr, why, lean=None, tick=0.05, at="", ref=None):
    value = r2(qty * px)
    fee = buy_charges(value)
    target = _tick_up(px + SETTINGS["target"] * atr, tick) if atr and SETTINGS["target"] else None
    state["cash"] = r2(state["cash"] - value - fee)
    state["fees"] = r2(state["fees"] + fee)
    state["orders"] += 1
    pos = {"sym": sym, "qty": int(qty), "price": px, "date": day, "atr": r2(atr) if atr else None,
           "target": target, "fee": fee}
    if ref:
        pos["ref"] = [ref[0], r2(ref[1])]
    state["positions"].append(pos)
    o = {"side": "BUY", "sym": sym, "qty": int(qty), "price": px, "value": value, "fee": fee, "why": why,
         "target": target}
    if lean is not None:
        o["lean"] = round(lean, 4)
    if at:
        o["at"] = at
    return o


def _sell(state, pos, px, day, why, held, at=""):
    qty = pos["qty"]
    value = r2(qty * px)
    fee = sell_charges(value)
    cost = r2(qty * pos["price"] + (pos.get("fee") or 0))
    pnl = r2(value - fee - cost)
    state["cash"] = r2(state["cash"] + value - fee)
    state["fees"] = r2(state["fees"] + fee)
    state["realized"] = r2(state["realized"] + pnl)
    state["closed"] += 1
    state["wins"] += 1 if pnl > 0 else 0
    state["orders"] += 1
    state["positions"].remove(pos)
    o = {"side": "SELL", "sym": pos["sym"], "qty": qty, "price": px, "value": value, "fee": fee, "why": why,
         "pnl": pnl, "pnl_pct": round(100 * pnl / cost, 2) if cost else 0.0, "entry": pos["price"],
         "bought": pos["date"], "held": held}
    if at:
        o["at"] = at
    return o


# ---------------------------------------------------------------- the two phases

def open_phase(state, day, quote, held, universe=None, ticks=None, paused=False, at=""):
    """Fill what the last close queued. quote(sym) -> (live price, today's open, today's high so far) or
    None when there is no trustworthy price; held(date_bought) -> sessions held up to `day`."""
    ticks = ticks or {}
    orders, notes = [], []
    state["last_open"] = day
    if paused:
        notes.append("Paused in the app: no orders this morning.")
        return orders, notes
    n = 0
    # 1. resting target sells (a GTT at the target): a gap above it fills at the open
    for p in list(state["positions"]):
        if p["date"] >= day or not p.get("target"):
            continue
        q = quote(p["sym"])
        if not q:
            continue
        _, o, h = q
        if o and o >= p["target"]:
            orders.append(_sell(state, p, r2(o), day, "target", held(p["date"]), at))
            n += 1
        elif h and h >= p["target"]:
            orders.append(_sell(state, p, p["target"], day, "target", held(p["date"]), at))
            n += 1
    # 2. sales the last review queued
    keep = []
    for it in state["queue"].get("sell", []):
        p = find(state, it["sym"])
        if not p:
            continue
        q = quote(it["sym"])
        if not q:
            keep.append(it)
            notes.append("No trustworthy price for %s: its sale waits for the next run." % it["sym"])
            continue
        px = sell_price(q[0], ticks.get(it["sym"], 0.05))
        why = risk_check(state, "SELL", p["sym"], p["qty"], px, None, n)
        if why:
            keep.append(it)
            notes.append("%s sale blocked: %s." % (p["sym"], "; ".join(why)))
            continue
        orders.append(_sell(state, p, px, day, it.get("why") or "review", held(p["date"]), at))
        n += 1
    # 3. the buys, best rank first
    for it in state["queue"].get("buy", []):
        sym = it["sym"]
        if find(state, sym):
            continue
        q = quote(sym)
        if not q:
            notes.append("No trustworthy price for %s: not bought." % sym)
            continue
        px = buy_price(q[0], ticks.get(sym, 0.05))
        qty = shares_for(px, state["cash"])
        why = risk_check(state, "BUY", sym, qty, px, universe, n)
        if why:
            notes.append("%s not bought: %s." % (sym, "; ".join(why)))
            continue
        made = state["queue"].get("made", "")
        orders.append(_buy(state, sym, qty, px, day, it.get("atr"), "signal", it.get("lean"),
                           ticks.get(sym, 0.05), at, (made, it["close"]) if made and it.get("close") else None))
        n += 1
    state["queue"] = {"made": state["queue"].get("made", ""), "buy": [], "sell": keep}
    return orders, notes


def review_due(prev_sessions, sessions, every=None):
    every = int(every or SETTINGS["days"])
    return any(k % every == every - 1 for k in range(prev_sessions + 1, sessions + 1))


def close_phase(state, day, bar, ranking, sessions, held, universe=None, paused=False, index_close=None,
                at=""):
    """The close of `day`. bar(sym) -> (open, high, low, close) over the sessions since the last close
    processed (the first open, the highest high, the lowest low, the last close) or None; ranking: every
    stock with a lean, best pick first ({sym, lean, atr, close}); sessions: sessions since the anchor."""
    orders, notes = [], []
    prev = int(state.get("sessions") or 0)
    if paused:
        notes.append("Paused in the app: no orders queued.")
    else:
        for p in list(state["positions"]):
            if p["date"] >= day or not p.get("target"):
                continue
            b = bar(p["sym"])
            if not b:
                continue
            o, h = b[0], b[1]
            if o and o >= p["target"]:
                orders.append(_sell(state, p, r2(o), day, "target", held(p["date"]), at))
            elif h and h >= p["target"]:
                orders.append(_sell(state, p, p["target"], day, "target", held(p["date"]), at))
    close_of = {r["sym"]: r["close"] for r in ranking}

    def last(sym, fallback):
        b = bar(sym)
        if b and b[3]:
            return b[3]
        return close_of.get(sym) or fallback

    value = r2(sum(p["qty"] * last(p["sym"], p["price"]) for p in state["positions"]))
    cost = r2(sum(p["qty"] * p["price"] for p in state["positions"]))
    equity = r2(state["cash"] + value)
    K = max(0, min(MAX_SLOTS, int(equity // TARGET_VALUE)))
    is_review = review_due(prev, sessions)
    sells, buys = [], []
    if not paused:
        if is_review:
            keep = {r["sym"] for r in ranking[:KEEP_MULT * K]}
            sells = [{"sym": p["sym"], "why": "review"} for p in state["positions"] if p["sym"] not in keep]
        free = K - (len(state["positions"]) - len(sells))
        cash = state["cash"]
        for s in sells:
            p = find(state, s["sym"])
            v = p["qty"] * last(p["sym"], p["price"]) * (1 - SLIP)
            cash += v - sell_charges(v)
        held_syms = {p["sym"] for p in state["positions"]}
        for r in ranking:
            if free <= 0 or -r["lean"] <= 0:
                break
            if r["sym"] in held_syms or r["sym"] in BLOCKED or (universe is not None and r["sym"] not in universe):
                continue
            px = r["close"] * (1 + SLIP)
            qty = shares_for(px, cash)
            if not qty:
                continue
            buys.append({"sym": r["sym"], "lean": r["lean"], "atr": r["atr"], "close": r["close"], "qty": qty})
            cash -= qty * px * (1 + FEE_BUFFER)
            free -= 1
    state["queue"] = {"made": day, "buy": buys, "sell": sells}
    state["sessions"] = sessions
    state["last_close"] = day
    state["slots"] = K
    # after the target sales: the day's book
    value = r2(sum(p["qty"] * last(p["sym"], p["price"]) for p in state["positions"]))
    cost = r2(sum(p["qty"] * p["price"] for p in state["positions"]))
    equity = r2(state["cash"] + value)
    snap = {"equity": equity, "cash": state["cash"], "value": value, "invested": cost,
            "unrealized": r2(value - cost), "realized": state["realized"], "fees": state["fees"],
            "deposited": state["deposited"], "pnl": r2(equity - state["deposited"]),
            "positions": len(state["positions"]), "slots": K, "sessions": sessions, "review": is_review,
            "nifty": r2(index_close) if index_close else None,
            "top": [[r["sym"], round(r["lean"], 4)] for r in ranking[:TOP_N]],
            "marks": [[p["sym"], r2(last(p["sym"], p["price"]))] for p in state["positions"]]}
    return orders, notes, snap


def adjust_for_actions(state, close_on):
    """Splits and bonuses: the data back-adjusts prices before the ex-date, so a holding's signal-day
    close moves by the split factor. close_on(sym, date) -> that close in today's data, or None.
    Shares are multiplied and prices divided so the holding's value is unchanged. -> notes."""
    notes = []
    for p in state["positions"]:
        ref = p.get("ref")
        if not ref:
            continue
        now_c = close_on(p["sym"], ref[0])
        if not now_c or not ref[1]:
            continue
        f = now_c / ref[1]
        if 0.9 <= f <= 1.1:
            continue
        old_qty = p["qty"]
        p["qty"] = max(1, int(round(old_qty / f)))
        p["price"] = r2(p["price"] * old_qty / p["qty"])
        if p.get("target"):
            p["target"] = r2(p["target"] * f)
        if p.get("atr"):
            p["atr"] = r2(p["atr"] * f)
        p["ref"] = [ref[0], r2(now_c)]
        notes.append("Corporate action in %s: %d shares are now %d at an average of ₹%s." % (
            p["sym"], old_qty, p["qty"], inr(p["price"], 2)))
    return notes


# ---------------------------------------------------------------- calendar

def next_sessions(iso, n, known=()):
    """The next n weekdays after iso that are not known holidays."""
    d, out = datetime.date.fromisoformat(iso), []
    while len(out) < n:
        d += datetime.timedelta(days=1)
        s = d.isoformat()
        if d.weekday() < 5 and s not in HOLIDAYS:
            out.append(s)
    return out


def next_review(day, sessions):
    every = int(SETTINGS["days"])
    k = sessions + 1
    while k % every != every - 1:
        k += 1
    return next_sessions(day, k - sessions)[-1]


# ---------------------------------------------------------------- live market data

def load_market(now, held_syms=(), cache_dir=None):
    """Daily bars (Upstox, corporate actions adjusted) for the Nifty 50 and anything held, on the index's
    calendar; today's bar only once the session is over. Also whether today is a trading day."""
    import nse_data
    import nse_strategy as ns
    uni = nse_data.load_universe()
    ents = list(uni["stocks"])
    have = {e["symbol"] for e in ents}
    for s in sorted(set(held_syms) - have):
        hit = None
        try:
            hit = nse_data.resolve(s)
        except Exception:
            hit = None
        if hit and hit.get("symbol") == s:
            ents.append(hit)
    store = nse_data.BarStore(cache_dir=cache_dir or os.environ.get("NSE_TM_CACHE") or "/tmp/live-portfolio-cache")
    P = ns.load_panel(store, ents, uni["index"], years=1, history=False, now=now)
    idx_rows, _ = store.bars_daily(uni["index"], years=1, now=now)
    today = now.astimezone(IST).date().isoformat()
    today_trading = any(nse_data.ist_date(b[0]).isoformat() == today for b in idx_rows)
    return P, uni, today_trading


def rank_at(P, t):
    """Every stock's 5-day swing lean at the close of day t, best pick ('sell' = most negative) first."""
    import numpy as np
    import nse_strategy as ns
    rows = []
    pool = int(SETTINGS["pool"])
    for j, sym in enumerate(P.syms):
        c = P.C[t, j]
        if np.isnan(c):
            continue
        lean = float(ns.swing_leans(P.O[:, j], P.H[:, j], P.L[:, j], P.C[:, j], P.ticks[j], pool, [t],
                                    REPLAYS, SEED, SWING_DAYS)[0])
        if np.isnan(lean):
            continue
        a = P.ATR[t, j]
        rows.append({"sym": sym, "lean": round(lean, 6), "_l": lean,
                     "atr": r2(a) if not np.isnan(a) else None, "close": r2(c)})
    rows.sort(key=lambda r: r["_l"] if SETTINGS["pick"] == "sell" else -r["_l"])
    for r in rows:
        del r["_l"]
    return rows


def read_quotes(paths, uni):
    """TradingView quotes as the batch tool returns them ({"data": {"NSE:X": {...}}}), a plain mapping of
    the same, or a list of {symbol, close, open, high, low}. -> {SYMBOL: {close, open, high, low}}."""
    tv2sym = {}
    for e in list(uni["stocks"]) + [uni["index"]]:
        tv2sym[e.get("tv") or ("NSE:" + e["symbol"])] = e["symbol"]
        tv2sym[e["symbol"]] = e["symbol"]
    out = {}
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
        data = doc.get("data", doc) if isinstance(doc, dict) else doc
        items = data.items() if isinstance(data, dict) else [((x or {}).get("symbol"), x) for x in data or []]
        for k, v in items:
            if not k or not isinstance(v, dict):
                continue
            k = str(k).replace("\\u0026", "&")
            sym = tv2sym.get(k) or tv2sym.get("NSE:" + k.split(":")[-1]) or k.split(":")[-1]
            try:
                out[sym] = {c: float(v[c]) for c in ("close", "open", "high", "low") if v.get(c) is not None}
            except (TypeError, ValueError):
                continue
    return out


# ---------------------------------------------------------------- one run

def _ist(now):
    return now.astimezone(IST)


def plan(state, now, P, today_trading, tv_session=None):
    """The steps this run takes, in order: ('close', day) for the latest complete session before today
    that has not been closed, ('open', today), ('close', today). today_trading: Upstox has a bar for
    today; tv_session: TradingView's quotes moved since the last close (None = not known yet)."""
    now = _ist(now)
    today = now.date().isoformat()
    mins = now.hour * 60 + now.minute
    steps = []
    before = [d for d in P.dates if d < today]
    if before and before[-1] > state["last_close"] and before[-1] >= state["anchor"]:
        steps.append(("close", before[-1]))
    trading = (now.weekday() < 5 and today not in HOLIDAYS and
               (today_trading or tv_session is None or bool(tv_session)))
    if trading and mins >= OPEN_MIN and today >= state["start"] and state["last_open"] < today:
        steps.append(("open", today))
    if (trading and mins >= CLOSE_MIN and today >= state["anchor"] and state["last_close"] < today
            and P.dates and P.dates[-1] == today):
        steps.append(("close", today))
    return steps, trading


def tv_session_today(quotes, P):
    """True when most quoted stocks traded at a price other than the last close in the data (a holiday
    leaves TradingView showing the last session), None when there is nothing to compare."""
    if not quotes or not P.dates:
        return None
    diff = same = 0
    for j, s in enumerate(P.syms):
        q = quotes.get(s)
        c = P.C[-1, j]
        if not q or not q.get("close") or c != c:
            continue
        if abs(q["close"] - c) > 1e-6 or abs((q.get("open") or q["close"]) - P.O[-1, j]) > 1e-6:
            diff += 1
        else:
            same += 1
    if diff + same == 0:
        return None
    return diff > same


def idle_reason(state, now, trading):
    now = _ist(now)
    today = now.date().isoformat()
    mins = now.hour * 60 + now.minute
    if now.weekday() >= 5:
        return "NSE is closed today (weekend)."
    if today in HOLIDAYS or not trading:
        return "NSE is closed today (holiday) or today's prices are not out yet."
    if today < state["start"] and mins < CLOSE_MIN:
        return "The bot starts trading on %s; the first buy list is made at today's close." % state["start"]
    if mins < OPEN_MIN:
        return "The market has not opened yet."
    return "Nothing to do: this session's %s is already done." % ("close" if mins >= CLOSE_MIN else "open")


def execute(db, quotes_paths, now=None, market=None):
    """Run everything due now. db: {"state", "version", "paused", "deposits"}. -> (out, message)."""
    import numpy as np
    now = _ist(now or datetime.datetime.now(IST))
    state = db.get("state")
    version = db.get("version")
    if state:
        verify_state(state)
    else:
        state, version = new_state(), None
    paused = bool(db.get("paused"))
    held_syms = {p["sym"] for p in state["positions"]}
    P, uni, today_trading = market or load_market(now, held_syms)
    universe = {e["symbol"] for e in uni["stocks"]}
    ticks = {s: P.ticks[j] for j, s in enumerate(P.syms)}
    quotes = read_quotes(quotes_paths, uni)
    today = now.date().isoformat()
    at = now.isoformat(timespec="seconds")

    # today's bar from TradingView when Upstox has not published it after the close
    if (now.hour * 60 + now.minute >= CLOSE_MIN + 5 and now.weekday() < 5 and today not in HOLIDAYS
            and (not P.dates or P.dates[-1] < today)):
        today_trading = _inject_today(P, quotes, uni, today) or today_trading

    tv_moved = tv_session_today(quotes, P) if not (P.dates and P.dates[-1] == today) else True
    steps, trading = plan(state, now, P, today_trading, tv_moved if tv_moved is not None else today_trading)
    deposits = apply_deposits(state, db.get("deposits")) if steps else []
    pos_of = {d: i for i, d in enumerate(P.dates)}
    cal = list(P.dates) + ([today] if trading and today not in pos_of else [])

    def held_until(day):
        return lambda bought: sum(1 for d in cal if bought <= d <= day)

    logs, lines = [], []
    for kind, day in steps:
        if kind == "open":
            last_c = {s: P.C[-1, j] for j, s in enumerate(P.syms)}

            def quote(sym, _q=quotes, _c=last_c):
                return _live_quote(sym, _q, _c)
            orders, notes = open_phase(state, day, quote, held_until(day), universe, ticks, paused, at)
            log = {"date": day, "phase": "open", "at": at, "orders": orders, "notes": notes,
                   "cash": state["cash"], "late": now.hour * 60 + now.minute >= CLOSE_MIN}
            logs.append(("log/%s-o" % day, log))
            lines.append(_open_message(orders, notes, state))
        else:
            t = pos_of[day]
            gap = _fill_missing_closes(P, t, quotes if day == today else {}, universe)
            if len(gap) > 0.1 * len(universe):
                lines.append("Waiting for %s's closing prices (%d stocks have none yet): the close is done at "
                             "the next run." % (day, len(gap)))
                continue
            ranking = rank_at(P, t)
            t_from = next((i for i, d in enumerate(P.dates) if d > state["last_close"]), t)
            t_from = min(t_from, t)
            idx = {s: j for j, s in enumerate(P.syms)}

            def bar(sym, _t0=t_from, _t1=t, _idx=idx, _day=day):
                j = _idx.get(sym)
                if j is None:
                    return None
                o = P.O[_t0:_t1 + 1, j]
                h = P.H[_t0:_t1 + 1, j]
                lo = P.L[_t0:_t1 + 1, j]
                c = P.C[_t0:_t1 + 1, j]
                ok = ~np.isnan(c)
                if not ok.any():
                    return None
                first = int(np.argmax(ok))
                b = [float(o[first]), float(np.nanmax(h)), float(np.nanmin(lo)), float(c[ok][-1])]
                q = quotes.get(sym) if _day == today else None
                if q and q.get("high") and q.get("close") and _sane(q["close"], b[3], 0.97, 1.03):
                    b[1] = max(b[1], q["high"])
                return tuple(b)
            sessions = sum(1 for d in P.dates if state["anchor"] < d <= day)

            def close_on(sym, d, _idx=idx):
                j, i = _idx.get(sym), pos_of.get(d)
                if j is None or i is None:
                    return None
                return _num(P.C[i, j])
            ca_notes = adjust_for_actions(state, close_on)
            orders, notes, snap = close_phase(state, day, bar, ranking, sessions, held_until(day), universe,
                                              paused, _num(P.idx_close[t]), at)
            notes = ca_notes + notes
            snap["next_review"] = next_review(day, sessions)
            snap["queue"] = state["queue"]
            log = {"date": day, "phase": "close", "at": at, "orders": orders, "notes": notes}
            log.update(snap)
            logs.append(("log/%s-c" % day, log))
            lines.append(_close_message(orders, notes, snap, state, day))

    if not steps:
        lines.append(idle_reason(state, now, trading))
    if deposits:
        lines.insert(0, "Added ₹%s to the balance." % inr(sum(d["amount"] for d in deposits)))
    message = " ".join(x for x in lines if x)
    ops = []
    if steps or not db.get("state"):
        seal(state, now)
        op = {"op": "set", "path": "desk/state", "data": state}
        if version:
            op["ifVersion"] = int(version)
        ops.append(op)
        for path, doc in logs:
            ops.append({"op": "set", "path": path, "data": doc})
    out = {"ops": ops, "message": message, "steps": [list(s) for s in steps], "at": at}
    return out, message


def _num(x):
    try:
        f = float(x)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _sane(px, ref, lo=SANE[0], hi=SANE[1]):
    return bool(px and ref and lo <= px / ref <= hi)


def _live_quote(sym, quotes, last_close):
    """(price, open, high) from TradingView when it is close enough to the last close to trust; else the
    latest 5-minute bar from Upstox; else None."""
    ref = _num(last_close.get(sym))
    q = quotes.get(sym)
    if q and q.get("close") and (ref is None or _sane(q["close"], ref)):
        o = q.get("open") or q["close"]
        h = q.get("high") or q["close"]
        if ref and not _sane(o, ref):
            o = q["close"]
        return (q["close"], o, max(h, q["close"]))
    got = LIVE_FALLBACK(sym) if LIVE_FALLBACK else None
    if got and (ref is None or _sane(got[0], ref)):
        return got
    return None


def upstox_live(sym):
    """(last price, today's open, today's high) from today's 5-minute bars on Upstox, or None."""
    try:
        import nse_data
        uni = nse_data.load_universe()
        ent = next((e for e in uni["stocks"] if e["symbol"] == sym), None)
        if not ent:
            return None
        bars = nse_data.upstox_5m_today(ent["upstox"])
        if not bars:
            return None
        return (float(bars[-1][4]), float(bars[0][1]), max(float(b[2]) for b in bars))
    except Exception:
        return None


LIVE_FALLBACK = upstox_live


def _fill_missing_closes(P, t, quotes, universe):
    """Upstox sometimes has the index's bar for a day before every stock's: fill the gaps from
    TradingView's quotes (that day's open, high, low, close). -> the stocks still without a close."""
    import numpy as np
    import nse_strategy as ns
    miss = [j for j, s in enumerate(P.syms) if s in universe and np.isnan(P.C[t, j])]
    filled = False
    for j in miss:
        q = quotes.get(P.syms[j])
        prev = P.C[t - 1, j] if t else np.nan
        if q and q.get("close") and (np.isnan(prev) or _sane(q["close"], prev)):
            c = q["close"]
            P.O[t, j] = q.get("open") or c
            P.H[t, j] = max(q.get("high") or c, c)
            P.L[t, j] = min(q.get("low") or c, c)
            P.C[t, j] = c
            filled = True
    if filled:
        P2 = ns.Panel(P.dates, P.syms, P.names, P.ticks, P.O, P.H, P.L, P.C, P.member, P.idx_close)
        P.__dict__.update(P2.__dict__)
    return [P.syms[j] for j in miss if np.isnan(P.C[t, j])]


def _inject_today(P, quotes, uni, today):
    """Append today's bar for every stock from TradingView quotes (when Upstox has not published it).
    True when the quotes show the market traded today."""
    import numpy as np
    if not quotes or not P.dates:
        return False
    idx_sym = uni["index"]["symbol"]
    qi = quotes.get(idx_sym)
    last_idx = _num(P.idx_close[-1])
    if not qi or not qi.get("close") or last_idx is None:
        return False
    have = sum(1 for s in P.syms if s in quotes)
    if have < 0.9 * len(P.syms):
        return False
    same = sum(1 for j, s in enumerate(P.syms) if s in quotes and abs(quotes[s]["close"] - P.C[-1, j]) < 1e-6)
    if same > 0.8 * have:
        return False        # every price equals the last close: no session today
    row = np.full((4, P.N), np.nan)
    for j, s in enumerate(P.syms):
        q = quotes.get(s)
        if q and q.get("close"):
            row[:, j] = [q.get("open") or q["close"], q.get("high") or q["close"], q.get("low") or q["close"], q["close"]]
    import nse_strategy as ns
    O = np.vstack([P.O, row[0]])
    H = np.vstack([P.H, row[1]])
    L = np.vstack([P.L, row[2]])
    C = np.vstack([P.C, row[3]])
    member = np.vstack([P.member, P.member[-1:]])
    P2 = ns.Panel(list(P.dates) + [today], P.syms, P.names, P.ticks, O, H, L, C, member,
                  np.append(P.idx_close, qi["close"]))
    P.__dict__.update(P2.__dict__)
    return True


def _fmt_fill(o):
    return "%s %d @ %s" % (o["sym"], o["qty"], inr(o["price"], 2))


def _open_message(orders, notes, state):
    buys = [o for o in orders if o["side"] == "BUY"]
    sells = [o for o in orders if o["side"] == "SELL"]
    parts = []
    for o in sells:
        parts.append("Sold %s (%s, %s%s after ₹%s charges)." % (
            _fmt_fill(o), o["why"], "+" if o["pnl"] >= 0 else "-", "₹" + inr(abs(o["pnl"])), inr(o["fee"])))
    if buys:
        parts.append("Bought %d for ₹%s: %s." % (len(buys), inr(sum(o["value"] for o in buys)),
                                                 ", ".join(_fmt_fill(o) for o in buys)))
    if not orders:
        parts.append(notes[0] if notes else "No orders this morning.")
    elif notes:
        parts.append(notes[0])
    parts.append("Cash ₹%s." % inr(state["cash"]))
    return " ".join(parts)


def _close_message(orders, notes, snap, state, day):
    parts = []
    for o in orders:
        parts.append("Target hit: sold %s (%s%s after ₹%s charges)." % (
            _fmt_fill(o), "+" if o["pnl"] >= 0 else "-", "₹" + inr(abs(o["pnl"])), inr(o["fee"])))
    q = state["queue"]
    if day < state["start"]:
        if q["buy"]:
            parts.append("Ready for %s: %d buys at about ₹7,500 each (%s)." % (
                state["start"], len(q["buy"]), ", ".join(b["sym"] for b in q["buy"])))
    else:
        pnl = snap["pnl"]
        parts.append("Close %s: account ₹%s (%s%s, %s%.2f%%), %d holdings." % (
            day, inr(snap["equity"]), "+" if pnl >= 0 else "-", "₹" + inr(abs(pnl)), "+" if pnl >= 0 else "-",
            abs(100 * pnl / snap["deposited"]) if snap["deposited"] else 0.0, snap["positions"]))
        if q["sell"]:
            parts.append("Review: selling %s at the next open." % ", ".join(s["sym"] for s in q["sell"]))
        if q["buy"]:
            parts.append("Next open buys: %s." % ", ".join(b["sym"] for b in q["buy"]))
    if notes:
        parts.append(notes[0])
    return " ".join(parts)


# ---------------------------------------------------------------- command line

def _read_db(path):
    with open(path, encoding="utf-8") as fh:
        db = json.load(fh)
    if not isinstance(db, dict):
        raise BotError("%s should hold {\"state\", \"version\", \"paused\", \"deposits\"}" % path)
    st = db.get("state")
    if isinstance(st, dict) and "data" in st and "cash" not in st:
        db["state"] = st["data"]
    deps = db.get("deposits") or []
    if isinstance(deps, dict):
        deps = [dict(v, id=k) if isinstance(v, dict) else {"id": k, "amount": v} for k, v in deps.items()]
    norm = []
    for d in deps:
        if isinstance(d, dict):
            data = d.get("data") if isinstance(d.get("data"), dict) else d
            norm.append({"id": d.get("id") or data.get("id"), "amount": data.get("amount")})
    db["deposits"] = norm
    return db


def cmd_prepare(args, now=None, market=None):
    now = _ist(now or datetime.datetime.now(IST))
    db = _read_db(args.db)
    state = db.get("state")
    if state:
        verify_state(state)
    else:
        state = new_state()
    held = {p["sym"] for p in state["positions"]}
    P, uni, today_trading = market or load_market(now, held)
    steps, trading = plan(state, now, P, today_trading, None)
    today = now.date().isoformat()
    tv = {e["symbol"]: e.get("tv") or "NSE:" + e["symbol"] for e in list(uni["stocks"]) + [uni["index"]]}
    need = []
    late_bar = (now.hour * 60 + now.minute >= CLOSE_MIN + 5 and now.weekday() < 5 and today not in HOLIDAYS
                and (not P.dates or P.dates[-1] < today) and today >= state["anchor"])
    gaps = False
    if P.dates and P.dates[-1] == today and any(k == "close" and d == today for k, d in steps):
        import numpy as np
        gaps = any(np.isnan(P.C[-1, j]) for j, s in enumerate(P.syms) if s in {e["symbol"] for e in uni["stocks"]})
    if late_bar or gaps:
        need = [uni["index"]["symbol"]] + [e["symbol"] for e in uni["stocks"]] + sorted(held)
    elif steps:
        need = [uni["index"]["symbol"]] + sorted(held)
        need += [s["sym"] for s in state["queue"].get("buy", [])]
        if any(k == "close" and d < today for k, d in steps) and any(k == "open" for k, _ in steps):
            need += [e["symbol"] for e in uni["stocks"]]   # a fresh queue will be made first
    seen, syms = set(), []
    for s in need:
        if s not in seen:
            seen.add(s)
            syms.append(tv.get(s) or "NSE:" + s)
    batches = [syms[i:i + 50] for i in range(0, len(syms), 50)]
    doc = {"steps": [list(s) for s in steps], "quote_batches": batches,
           "columns": ["close", "open", "high", "low"],
           "idle": None if (steps or late_bar) else idle_reason(state, now, trading)}
    print(json.dumps(doc, ensure_ascii=False))
    return doc


def cmd_run(args, now=None, market=None):
    db = _read_db(args.db)
    out, message = execute(db, args.quotes, now=now, market=market)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, separators=(",", ":"))
    print("WRITES: %d database write%s in %s" % (len(out["ops"]), "" if len(out["ops"]) == 1 else "s", args.out))
    print("MESSAGE: " + message)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="paper_bot", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="print a new account state")
    p = sub.add_parser("prepare", help="what this run will do and which quotes it needs")
    p.add_argument("db")
    r = sub.add_parser("run", help="do it; writes the database writes and the message")
    r.add_argument("db")
    r.add_argument("quotes", nargs="*")
    r.add_argument("--out", default=os.path.join("run", "out.json"))
    a = ap.parse_args(argv)
    try:
        if a.cmd == "init":
            print(json.dumps(new_state(), ensure_ascii=False))
        elif a.cmd == "prepare":
            cmd_prepare(a)
        else:
            cmd_run(a)
    except BotError as e:
        print("ERROR: %s" % e)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
