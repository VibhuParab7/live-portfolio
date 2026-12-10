"""Tests for the paper bot: money, sizing, the account state, both phases and whole runs on made-up data.
No network: the market is passed in and the Upstox fallback is switched off.

    python3 -m unittest bot/test_paper_bot.py -v
"""
import datetime
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_bot as pb  # noqa: E402
import nse_strategy as ns  # noqa: E402

pb.LIVE_FALLBACK = None
IST = pb.IST


def weekdays(a, b):
    d, out = datetime.date.fromisoformat(a), []
    end = datetime.date.fromisoformat(b)
    while d <= end:
        if d.weekday() < 5 and d.isoformat() not in pb.HOLIDAYS:
            out.append(d.isoformat())
        d += datetime.timedelta(days=1)
    return out


def synth(n=40, seed=3, end="2027-02-26"):
    dates = weekdays("2025-11-03", end)
    rng = np.random.default_rng(seed)
    T = len(dates)
    base = rng.uniform(150, 3200, n)
    C = base * np.exp(np.cumsum(rng.normal(0, 0.016, (T, n)), 0))
    pc = np.vstack([C[:1], C[:-1]])
    O = pc * np.exp(rng.normal(0, 0.005, (T, n)))
    H = np.maximum(O, C) * (1 + np.abs(rng.normal(0, 0.007, (T, n))))
    L = np.minimum(O, C) * (1 - np.abs(rng.normal(0, 0.007, (T, n))))
    idx = 25000 * np.exp(np.cumsum(rng.normal(0, 0.008, T)))
    syms = ["S%02d" % i for i in range(n)]
    full = ns.Panel(dates, syms, syms, [0.05] * n, O, H, L, C, np.ones((T, n), bool), idx)
    uni = {"stocks": [{"symbol": s, "tv": "NSE:" + s, "name": s, "tick": 0.05, "upstox": "x"} for s in syms],
           "index": {"symbol": "NIFTY", "tv": "NSE:NIFTY", "upstox": "y", "tick": 0.05}}
    return full, uni


FULL, UNI = synth()


def upto(day):
    """The data as a run would see it: daily bars up to `day`."""
    t = FULL.dates.index(day) + 1
    P = ns.Panel(FULL.dates[:t], FULL.syms, FULL.names, FULL.ticks, FULL.O[:t], FULL.H[:t], FULL.L[:t],
                 FULL.C[:t], FULL.member[:t], FULL.idx_close[:t])
    P.errors = {}
    return P


def at(day, hh, mm):
    d = datetime.date.fromisoformat(day)
    return datetime.datetime(d.year, d.month, d.day, hh, mm, tzinfo=IST)


def market(day, hh, mm):
    """(Panel, universe, today_trading) as load_market returns them at that time."""
    trading = day in FULL.dates
    if hh * 60 + mm >= pb.CLOSE_MIN and trading:
        P = upto(day)
    else:
        P = upto(max(d for d in FULL.dates if d < day))
    return P, UNI, trading


def quotes_file(day, kind="open"):
    """TradingView-shaped quotes: at the open the live price is the day's open, at the close the close."""
    t = FULL.dates.index(day)
    data = {}
    for j, s in enumerate(FULL.syms):
        o, h, lo, c = (float(FULL.O[t, j]), float(FULL.H[t, j]), float(FULL.L[t, j]), float(FULL.C[t, j]))
        if kind == "open":
            data["NSE:" + s] = {"close": o, "open": o, "high": o, "low": o}
        else:
            data["NSE:" + s] = {"close": c, "open": o, "high": h, "low": lo}
    data["NSE:NIFTY"] = {"close": float(FULL.idx_close[t]), "open": 0, "high": 0, "low": 0}
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as fh:
        json.dump({"count": len(data), "data": data, "missing": [], "success": True}, fh)
    return path


def run(db, day, hh, mm, quotes=None):
    """One scheduled run: the state goes through JSON (as the database would hold it)."""
    db = json.loads(json.dumps(db))
    out, msg = pb.execute(db, [quotes] if quotes else [], now=at(day, hh, mm), market=market(day, hh, mm))
    state = db["state"]
    version = db.get("version") or 0
    for op in out["ops"]:
        if op["path"] == "desk/state":
            state = json.loads(json.dumps(op["data"]))
            version = version + 1
    return {"state": state, "version": version, "paused": db.get("paused", False),
            "deposits": db.get("deposits", [])}, out, msg


def fresh():
    """The account as it is seeded in the database: Rs 1 lakh deposited, nothing traded."""
    st = pb.new_state()
    pb.apply_deposits(st, [{"id": "initial", "amount": 100000}])
    st["check"] = pb.checksum(st)
    return {"state": st, "version": 1, "paused": False, "deposits": [{"id": "initial", "amount": 100000}]}


class Money(unittest.TestCase):
    def test_indian_grouping(self):
        self.assertEqual(pb.inr(100000), "1,00,000")
        self.assertEqual(pb.inr(12345678.5, 2), "1,23,45,678.50")
        self.assertEqual(pb.inr(999), "999")
        self.assertEqual(pb.inr(-7500), "-7,500")

    def test_charges_match_the_engine(self):
        for b, s in [(7500, 7900), (6012.4, 5800), (9400, 9400)]:
            self.assertAlmostEqual(pb.buy_charges(b) + pb.sell_charges(s), ns.charges(b, s), delta=0.02)
        parts = pb.charge_parts(7500, "BUY")
        self.assertAlmostEqual(sum(parts.values()), pb.buy_charges(7500), delta=0.02)
        self.assertIn("dp", pb.charge_parts(7500, "SELL"))

    def test_prices_on_the_tick(self):
        self.assertEqual(pb.buy_price(1325.6, 0.1), 1326.3)
        self.assertEqual(pb.sell_price(1325.6, 0.1), 1324.9)
        self.assertEqual(pb.buy_price(100.0, 0.05), 100.05)

    def test_sizing_near_7500(self):
        self.assertEqual(pb.shares_for(1325.6), 6)          # 7,953.6 is nearer 7,500 than 6,628
        self.assertEqual(pb.shares_for(300), 25)            # exactly 7,500
        self.assertEqual(pb.shares_for(9360), 1)            # one share inside the band
        self.assertEqual(pb.shares_for(13500), 0)           # one share is too much
        self.assertEqual(pb.shares_for(5655), 0)            # 1 share too little, 2 too much
        self.assertEqual(pb.shares_for(1000, cash=7000), 6)  # cash decides
        self.assertEqual(pb.shares_for(1000, cash=5000), 0)
        for px in np.linspace(80, 9500, 400):
            q = pb.shares_for(px)
            if q:
                self.assertTrue(pb.BAND[0] <= q * px <= pb.BAND[1])


class Account(unittest.TestCase):
    def test_new_state_and_check(self):
        st = pb.new_state()
        self.assertEqual(st["last_close"], "2026-12-10")
        pb.verify_state(st)
        again = json.loads(json.dumps(pb._canon(st)))        # 0.0 comes back as 0
        pb.verify_state(again)
        again["cash"] = 5
        with self.assertRaises(pb.BotError):
            pb.verify_state(again)

    def test_deposits_once(self):
        st = pb.new_state()
        got = pb.apply_deposits(st, [{"id": "a", "amount": 100000}, {"id": "b", "amount": "2500.5"},
                                     {"id": "c", "amount": -5}, {"id": "", "amount": 9}, {"id": "d"}])
        self.assertEqual([g["id"] for g in got], ["a", "b"])
        self.assertEqual(st["cash"], 102500.5)
        self.assertEqual(pb.apply_deposits(st, [{"id": "a", "amount": 100000}]), [])
        self.assertEqual(st["deposited"], 102500.5)

    def test_risk_gate(self):
        st = pb.new_state()
        st["cash"], st["slots"] = 7000.0, 1
        self.assertIn("cash", " ".join(pb.risk_check(st, "BUY", "S01", 8, 1000, {"S01"}, 0)))
        self.assertIn("Nifty 50", " ".join(pb.risk_check(st, "BUY", "ZZZ", 6, 1000, {"S01"}, 0)))
        self.assertIn("outside", " ".join(pb.risk_check(st, "BUY", "S01", 1, 5000, {"S01"}, 0)))
        self.assertEqual(pb.risk_check(st, "BUY", "S01", 6, 1000, {"S01"}, 0), [])
        self.assertIn("daily limit", " ".join(pb.risk_check(st, "BUY", "S01", 6, 1000, {"S01"}, 99)))
        self.assertIn("short", " ".join(pb.risk_check(st, "SELL", "S01", 6, 1000, None, 0)))


class Phases(unittest.TestCase):
    def setUp(self):
        self.st = pb.new_state()
        self.st.update(cash=100000.0, deposited=100000.0, slots=13)

    def test_open_fills_the_queue_and_targets(self):
        st = self.st
        st["positions"] = [{"sym": "A", "qty": 10, "price": 700.0, "date": "2026-12-14", "atr": 10.0,
                            "target": 760.0, "fee": 8.0},
                           {"sym": "B", "qty": 10, "price": 700.0, "date": "2026-12-14", "atr": 10.0,
                            "target": 760.0, "fee": 8.0},
                           {"sym": "C", "qty": 5, "price": 1500.0, "date": "2026-12-14", "atr": 20.0,
                            "target": None, "fee": 8.0}]
        st["queue"] = {"made": "2026-12-15", "sell": [{"sym": "C", "why": "review"}],
                       "buy": [{"sym": "D", "lean": -0.2, "atr": 5.0, "close": 300.0}]}
        q = {"A": (770.0, 765.0, 771.0), "B": (750.0, 740.0, 761.0), "C": (1510.0, 1500.0, 1515.0),
             "D": (301.0, 300.0, 302.0)}
        orders, notes = pb.open_phase(st, "2026-12-16", q.get, lambda d: 3, {"A", "B", "C", "D"})
        by = {(o["side"], o["sym"]): o for o in orders}
        self.assertEqual(by[("SELL", "A")]["price"], 765.0)    # gapped over the target: the open
        self.assertEqual(by[("SELL", "B")]["price"], 760.0)    # reached it later: the target
        self.assertEqual(by[("SELL", "C")]["why"], "review")
        buy = by[("BUY", "D")]
        self.assertTrue(pb.BAND[0] <= buy["value"] <= pb.BAND[1])
        self.assertEqual(buy["target"], pb._tick_up(buy["price"] + 6 * 5.0, 0.05))
        self.assertEqual(st["last_open"], "2026-12-16")
        self.assertEqual(st["queue"]["buy"], [])
        cash = 100000.0 + sum(o["value"] - o["fee"] if o["side"] == "SELL" else -(o["value"] + o["fee"])
                              for o in orders)
        self.assertAlmostEqual(st["cash"], cash, delta=0.05)

    def test_open_paused_and_missing_prices(self):
        st = self.st
        st["queue"] = {"made": "2026-12-15", "sell": [], "buy": [{"sym": "D", "lean": -0.2, "atr": 5.0, "close": 300.0}]}
        orders, notes = pb.open_phase(st, "2026-12-16", {}.get, lambda d: 1, None, paused=True)
        self.assertEqual(orders, [])
        self.assertIn("Paused", notes[0])
        st["queue"] = {"made": "2026-12-15", "sell": [], "buy": [{"sym": "D", "lean": -0.2, "atr": 5.0, "close": 300.0}]}
        orders, notes = pb.open_phase(st, "2026-12-17", {}.get, lambda d: 1, None)
        self.assertEqual(orders, [])
        self.assertIn("No trustworthy price", notes[0])

    def test_close_queues_the_best_leans(self):
        st = self.st
        ranking = [{"sym": "S%02d" % i, "lean": -0.3 + 0.02 * i, "atr": 10.0, "close": 500.0 + i} for i in range(30)]
        orders, notes, snap = pb.close_phase(st, "2026-12-11", lambda s: None, ranking, 0, lambda d: 1)
        self.assertEqual(snap["slots"], 13)
        buys = st["queue"]["buy"]
        self.assertEqual(len(buys), 13)
        self.assertTrue(all(b["lean"] < 0 for b in buys))
        self.assertEqual([b["sym"] for b in buys], ["S%02d" % i for i in range(13)])
        ranking = [{"sym": "S%02d" % i, "lean": -0.05 + 0.02 * i, "atr": 10.0, "close": 500.0} for i in range(30)]
        pb.close_phase(st, "2026-12-14", lambda s: None, ranking, 1, lambda d: 1)
        self.assertEqual(len(st["queue"]["buy"]), 3)           # only leans below zero are bought

    def test_review_every_20_sessions(self):
        self.assertTrue(pb.review_due(0, 19))
        self.assertFalse(pb.review_due(0, 18))
        self.assertFalse(pb.review_due(19, 20))
        self.assertTrue(pb.review_due(18, 40))
        self.assertEqual(pb.next_review("2026-12-11", 0), "2027-01-08")
        st = self.st
        st["positions"] = [{"sym": s, "qty": 10, "price": 700.0, "date": "2026-12-14", "atr": 10.0,
                            "target": 9999.0, "fee": 8.0} for s in ("S01", "S29")]
        st["cash"] = 86000.0
        ranking = [{"sym": "S%02d" % i, "lean": -0.3 + 0.02 * i, "atr": 10.0, "close": 700.0} for i in range(30)]
        pb.close_phase(st, "2027-01-08", lambda s: None, ranking, 19, lambda d: 19)
        self.assertEqual([s["sym"] for s in st["queue"]["sell"]], ["S29"])   # out of the top 26
        self.assertNotIn("S01", [b["sym"] for b in st["queue"]["buy"]])

    def test_target_at_the_close_and_mark_to_market(self):
        st = self.st
        st["cash"] = 92000.0
        st["positions"] = [{"sym": "A", "qty": 10, "price": 700.0, "date": "2026-12-14", "atr": 10.0,
                            "target": 760.0, "fee": 8.0}]
        bars = {"A": (705.0, 762.0, 700.0, 750.0)}
        orders, notes, snap = pb.close_phase(st, "2026-12-15", bars.get, [], 2, lambda d: 2)
        self.assertEqual(orders[0]["price"], 760.0)
        self.assertEqual(orders[0]["why"], "target")
        self.assertEqual(snap["positions"], 0)
        self.assertGreater(st["realized"], 0)
        self.assertEqual(snap["equity"], st["cash"])

    def test_corporate_action(self):
        st = self.st
        st["positions"] = [{"sym": "A", "qty": 5, "price": 1500.0, "date": "2026-12-14", "atr": 30.0,
                            "target": 1680.0, "fee": 8.0, "ref": ["2026-12-11", 1490.0]}]
        notes = pb.adjust_for_actions(st, lambda s, d: 745.0)   # a 1:2 split back-adjusted the data
        p = st["positions"][0]
        self.assertEqual((p["qty"], p["price"], p["target"], p["atr"]), (10, 750.0, 840.0, 15.0))
        self.assertIn("Corporate action", notes[0])
        self.assertEqual(pb.adjust_for_actions(st, lambda s, d: 745.0), [])


class Runs(unittest.TestCase):
    """Whole runs on made-up data, the state passing through JSON between runs as in the database."""

    def test_first_week(self):
        db = fresh()
        db, out, msg = run(db, "2026-12-11", 9, 41)                       # Friday morning: nothing yet
        self.assertEqual(out["ops"], [])
        self.assertIn("starts trading", msg)
        db, out, msg = run(db, "2026-12-11", 15, 41, quotes_file("2026-12-11", "close"))
        self.assertEqual(out["steps"], [["close", "2026-12-11"]])
        st = db["state"]
        self.assertEqual(st["cash"], 100000.0)
        self.assertEqual(st["slots"], 13)
        self.assertTrue(0 < len(st["queue"]["buy"]) <= 13)
        self.assertIn("Ready for 2026-12-14", msg)
        self.assertEqual([op["path"] for op in out["ops"]], ["desk/state", "log/2026-12-11-c"])
        queued = [b["sym"] for b in st["queue"]["buy"]]
        db, out, msg = run(db, "2026-12-14", 9, 41, quotes_file("2026-12-14", "open"))
        st = db["state"]
        self.assertEqual(out["steps"], [["open", "2026-12-14"]])
        self.assertEqual(sorted(p["sym"] for p in st["positions"]), sorted(queued))
        for p in st["positions"]:
            self.assertTrue(pb.BAND[0] <= p["qty"] * p["price"] <= pb.BAND[1])
            self.assertGreater(p["target"], p["price"])
        self.assertGreater(st["cash"], 0)
        self.assertIn("Bought %d" % len(queued), msg)
        self.assertEqual(out["ops"][0]["ifVersion"], 2)
        db, out, msg = run(db, "2026-12-14", 15, 41, quotes_file("2026-12-14", "close"))
        self.assertEqual(out["steps"], [["close", "2026-12-14"]])
        log = out["ops"][1]["data"]
        self.assertEqual(log["sessions"], 1)
        self.assertFalse(log["review"])
        self.assertEqual(log["next_review"], "2027-01-08")
        self.assertAlmostEqual(log["equity"], log["cash"] + log["value"], delta=0.05)
        db2, out2, msg2 = run(db, "2026-12-14", 15, 55, quotes_file("2026-12-14", "close"))   # a repeat
        self.assertEqual(out2["ops"], [])
        self.assertIn("already done", msg2)

    def test_missed_runs_catch_up(self):
        db = fresh()
        db, _, _ = run(db, "2026-12-11", 15, 41, quotes_file("2026-12-11", "close"))
        db, _, _ = run(db, "2026-12-14", 9, 41, quotes_file("2026-12-14", "open"))
        # Monday's close and all of Tuesday are missed; Wednesday morning catches up first
        db, out, msg = run(db, "2026-12-16", 9, 41, quotes_file("2026-12-16", "open"))
        self.assertEqual(out["steps"], [["close", "2026-12-15"], ["open", "2026-12-16"]])
        self.assertEqual(db["state"]["last_close"], "2026-12-15")
        self.assertEqual(db["state"]["sessions"], 2)
        # the morning run missed: the close run fills the queue at its own price first
        db, out, msg = run(db, "2026-12-17", 15, 41, quotes_file("2026-12-17", "close"))
        self.assertEqual(out["steps"], [["close", "2026-12-16"], ["open", "2026-12-17"], ["close", "2026-12-17"]])
        self.assertTrue(out["ops"][2]["data"]["late"])

    def test_holiday_and_weekend(self):
        db = fresh()
        db["state"]["last_close"] = "2026-12-24"
        db["state"]["last_open"] = "2026-12-24"
        db["state"]["check"] = pb.checksum(db["state"])
        _, out, msg = run(db, "2026-12-25", 9, 41)
        self.assertEqual(out["ops"], [])
        self.assertIn("closed", msg)

    def test_twenty_sessions_with_reviews_and_money_added(self):
        db = fresh()
        days = [d for d in FULL.dates if "2026-12-11" <= d <= "2027-02-26"]
        db, _, _ = run(db, days[0], 15, 41, quotes_file(days[0], "close"))
        reviews, sold, adds = 0, 0, 0
        for i, d in enumerate(days[1:], 1):
            if d == "2027-01-18":
                db["deposits"].append({"id": "more", "amount": 50000})
            db, out, _ = run(db, d, 9, 41, quotes_file(d, "open"))
            sold += sum(1 for op in out["ops"][1:] for o in op["data"]["orders"] if o["side"] == "SELL")
            db, out, _ = run(db, d, 15, 41, quotes_file(d, "close"))
            sold += sum(1 for o in out["ops"][1]["data"]["orders"] if o["side"] == "SELL")
            log = out["ops"][1]["data"]
            reviews += 1 if log["review"] else 0
            st = db["state"]
            self.assertEqual(st["sessions"], i)
            self.assertLessEqual(len(st["positions"]), pb.MAX_SLOTS)
            self.assertAlmostEqual(log["pnl"], log["equity"] - log["deposited"], delta=0.05)
            pb.verify_state(st)
        self.assertEqual(reviews, 2)                       # sessions 19 and 39
        self.assertEqual(db["state"]["deposited"], 150000.0)
        self.assertGreaterEqual(db["state"]["slots"], 18)  # more money, more stocks at ~7,500 each
        self.assertGreater(sold, 0)
        # cash is the deposits less what the orders cost: nothing appears from nowhere
        st = db["state"]
        held = sum(p["qty"] * p["price"] + p["fee"] for p in st["positions"])
        self.assertAlmostEqual(st["cash"] + held, st["deposited"] + st["realized"], delta=1.0)

    def test_paused(self):
        db = fresh()
        db["paused"] = True
        db, out, msg = run(db, "2026-12-11", 15, 41, quotes_file("2026-12-11", "close"))
        self.assertEqual(db["state"]["queue"]["buy"], [])
        self.assertIn("Paused", msg)

    def test_prepare_asks_for_the_right_quotes(self):
        db = fresh()
        db, _, _ = run(db, "2026-12-11", 15, 41, quotes_file("2026-12-11", "close"))
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w") as fh:
            json.dump(db, fh)
        args = type("A", (), {"db": path})
        doc = pb.cmd_prepare(args, now=at("2026-12-14", 9, 41), market=market("2026-12-14", 9, 41))
        want = ["NSE:NIFTY"] + ["NSE:" + b["sym"] for b in db["state"]["queue"]["buy"]]
        self.assertEqual(doc["quote_batches"][0], want)
        self.assertEqual(doc["steps"], [["open", "2026-12-14"]])
        doc = pb.cmd_prepare(args, now=at("2026-12-12", 9, 41), market=market("2026-12-12", 9, 41))
        self.assertTrue(doc["idle"])

    def test_close_without_upstox_bar_uses_tradingview(self):
        db = fresh()
        db, _, _ = run(db, "2026-12-11", 15, 41, quotes_file("2026-12-11", "close"))
        db, _, _ = run(db, "2026-12-14", 9, 41, quotes_file("2026-12-14", "open"))
        P = upto("2026-12-11")                                # Upstox has not published Monday's bar
        out, msg = pb.execute(json.loads(json.dumps(db)), [quotes_file("2026-12-14", "close")],
                              now=at("2026-12-14", 15, 45), market=(P, UNI, True))
        self.assertEqual(out["steps"], [["close", "2026-12-14"]])

    def test_quotes_shapes(self):
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w") as fh:
            fh.write('{"data": {"NSE:M\\u0026M": {"close": 3406, "open": 3360, "high": 3436, "low": 3358.2}},'
                     ' "success": true}')
        uni = {"stocks": [{"symbol": "M&M", "tv": "NSE:M&M"}], "index": {"symbol": "NIFTY", "tv": "NSE:NIFTY"}}
        self.assertEqual(pb.read_quotes([path], uni)["M&M"]["close"], 3406.0)


if __name__ == "__main__":
    unittest.main()
