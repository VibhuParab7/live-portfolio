#!/usr/bin/env python3
"""Data layer for nse-timemachine. Standard library only (certifi is used if present).

What it does
  * NSE symbols: the Nifty 50 (from NSE's own constituent list, with ISIN and
    tick size) and every NSE equity for search. `resolve()` understands
    RELIANCE, reliance, NSE:RELIANCE, RELIANCE.NS, M&M, "mahindra", BAJAJ-AUTO ...
  * Prices: Upstox's public historical-candle API first (official, free, no
    key, ~0.3 s a request), Yahoo Finance as the fallback (what the original
    trader-timemachine used). Live quotes and technicals come from the
    TradingView connector when Claude runs the skill (see SKILL.md).
  * A disk cache: history is fetched once and then topped up with only the
    missing days and today's bars, so a second run is instant.

Bars everywhere are tuples (ts, o, h, l, c, v): ts = UTC epoch seconds of the
bar's START, oldest first. Daily bars use ts = 00:00 IST of the day.
"""

import datetime
import gzip
import io
import json
import os
import re
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

VERSION = "1.1.0"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30), "IST")
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0 Safari/537.36 vibhu-nse-predictor/%s" % VERSION)
UPSTOX = "https://api.upstox.com/v3/historical-candle"
YAHOO_HOSTS = ("query2", "query1")
NSE_NIFTY50_CSV = "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv"
UPSTOX_MASTER = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
MAX_WORKERS = 8           # parallel requests (polite: Upstox allows far more)
CHUNK_DAYS = 28           # Upstox serves at most one month of 5-minute bars a request
OPEN_MIN = 9 * 60 + 15    # 9:15 IST
CLOSE_MIN = 15 * 60 + 30  # 3:30 PM IST
_HTTP_SLOTS = threading.Semaphore(MAX_WORKERS)


class DataError(Exception):
    pass


# ---------------------------------------------------------------- time (IST, no daylight saving)

def ist_now():
    return datetime.datetime.now(IST)


def to_ist(ts):
    return datetime.datetime.fromtimestamp(int(ts), IST)


def ist_date(ts):
    return to_ist(ts).date()


def market_phase(now=None):
    """'weekend', 'pre-market' (before 9:00), 'pre-open' (9:00-9:15), 'open' (9:15-15:30) or 'closed'.
    Exchange holidays are not listed here: on a holiday the data simply has no bars for the day."""
    now = now or ist_now()
    if now.tzinfo is None:
        now = now.replace(tzinfo=IST)
    now = now.astimezone(IST)
    if now.weekday() >= 5:
        return "weekend"
    m = now.hour * 60 + now.minute
    if m < 9 * 60:
        return "pre-market"
    if m < OPEN_MIN:
        return "pre-open"
    if m < CLOSE_MIN:
        return "open"
    return "closed"


# ---------------------------------------------------------------- HTTPS

_CTX = None
_CTX_LOCK = threading.Lock()


def _macos_root_bundle(cache_dir):
    """python.org builds on macOS ship without root certificates until 'Install Certificates.command'
    runs. Export the system's own roots with `security` so HTTPS still verifies (never disabled)."""
    path = os.path.join(cache_dir, "macos-roots.pem")
    try:
        if os.path.exists(path) and time.time() - os.path.getmtime(path) < 30 * 86400:
            return path
        out = subprocess.run(["security", "find-certificate", "-a", "-p",
                              "/System/Library/Keychains/SystemRootCertificates.keychain"],
                             capture_output=True, timeout=20).stdout
        if b"BEGIN CERTIFICATE" in out:
            os.makedirs(cache_dir, exist_ok=True)
            with open(path, "wb") as fh:
                fh.write(out)
            return path
    except Exception:
        pass
    return None


def ssl_context():
    global _CTX
    with _CTX_LOCK:
        if _CTX is not None:
            return _CTX
        ctx = None
        try:
            import certifi  # noqa: F401  (present in most Python installs that have pip packages)
            ctx = ssl.create_default_context(cafile=certifi.where())
        except Exception:
            ctx = None
        if ctx is None:
            ctx = ssl.create_default_context()
            paths = ssl.get_default_verify_paths()
            has_roots = bool((paths.cafile and os.path.exists(paths.cafile)) or
                             (paths.capath and os.path.isdir(paths.capath) and os.listdir(paths.capath)))
            if not has_roots and sys.platform == "darwin":
                pem = _macos_root_bundle(os.path.join(os.path.expanduser("~"), ".cache", "nse-timemachine"))
                if pem:
                    ctx = ssl.create_default_context(cafile=pem)
        _CTX = ctx
        return ctx


def http_get(url, timeout=20, accept="application/json", retries=1):
    """GET with gzip, one retry after a 429 or 5xx. Returns bytes or raises DataError."""
    headers = {"User-Agent": UA, "Accept": accept, "Accept-Encoding": "gzip"}
    last = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers=headers)
        try:
            with _HTTP_SLOTS:
                with urllib.request.urlopen(req, timeout=timeout, context=ssl_context()) as r:
                    raw = r.read()
                    if r.headers.get("Content-Encoding", "").lower() == "gzip" or raw[:2] == b"\x1f\x8b":
                        raw = gzip.decompress(raw)
                    return raw
        except urllib.error.HTTPError as e:
            last = "HTTP %d" % e.code
            body = b""
            try:
                body = e.read()[:400]
            except Exception:
                pass
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2.0 if e.code == 429 else 0.8)
                continue
            raise DataError("%s from %s %s" % (last, urllib.parse.urlsplit(url).netloc,
                                               body.decode("utf-8", "replace")[:200]))
        except ssl.SSLError as e:
            raise DataError("HTTPS certificate problem (%s). On a Mac with python.org Python, run "
                            "'Install Certificates.command' from the Python folder in Applications." % e)
        except (urllib.error.URLError, OSError) as e:
            last = str(getattr(e, "reason", e))
            if attempt < retries:
                time.sleep(0.8)
                continue
            raise DataError("could not reach %s: %s" % (urllib.parse.urlsplit(url).netloc, last))
    raise DataError("could not fetch %s: %s" % (url, last))


def get_json(url, timeout=20):
    raw = http_get(url, timeout=timeout)
    try:
        return json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        raise DataError("%s answered something that is not JSON" % urllib.parse.urlsplit(url).netloc)


# ---------------------------------------------------------------- symbols

_UNIVERSE = {}
_EQUITIES = {}


def _data_path(name, override_dir=None):
    if override_dir:
        p = os.path.join(override_dir, name)
        if os.path.exists(p):
            return p
    return os.path.join(DATA_DIR, name)


def load_universe(override_dir=None):
    """{'as_of', 'source', 'index': {...Nifty 50 index...}, 'stocks': [ {symbol, name, industry, isin,
    upstox, tv, yahoo, tick}, ... ]}. A refreshed copy in override_dir wins over the bundled one."""
    key = override_dir or ""
    if key not in _UNIVERSE:
        with open(_data_path("nifty50.json", override_dir), encoding="utf-8") as fh:
            _UNIVERSE[key] = json.load(fh)
    return _UNIVERSE[key]


def load_equities(override_dir=None):
    """Every NSE equity (EQ/BE series): [[symbol, name, isin, tick], ...]."""
    key = override_dir or ""
    if key not in _EQUITIES:
        path = _data_path("nse_equities.json.gz", override_dir)
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            _EQUITIES[key] = json.load(fh)
    return _EQUITIES[key]


def tv_symbol(sym):
    """TradingView spelling on NSE: BAJAJ-AUTO -> NSE:BAJAJ_AUTO, M&M stays NSE:M&M."""
    return "NSE:" + sym.replace("-", "_")


def yahoo_symbol(sym):
    return sym + ".NS"


def make_entry(symbol, name, isin, tick, industry=""):
    return {"symbol": symbol, "name": name, "industry": industry, "isin": isin,
            "upstox": "NSE_EQ|%s" % isin, "tv": tv_symbol(symbol), "yahoo": yahoo_symbol(symbol),
            "tick": tick}


def _norm(s):
    return re.sub(r"[^A-Z0-9&]", "", s.upper())


ALIASES = {  # everyday names -> NSE symbols (Nifty 50 names people type)
    "ZOMATO": "ETERNAL", "TATAMOTORS": "TMPV", "TATA MOTORS": "TMPV", "AIRTEL": "BHARTIARTL",
    "BHARTI AIRTEL": "BHARTIARTL", "L&T": "LT", "LARSEN": "LT", "HUL": "HINDUNILVR",
    "HINDUSTAN UNILEVER": "HINDUNILVR", "SBI": "SBIN", "STATE BANK": "SBIN", "INTERGLOBE": "INDIGO",
    "JIO FINANCIAL": "JIOFIN", "JIO": "JIOFIN", "DR REDDY": "DRREDDY", "DR REDDYS": "DRREDDY",
    "BAJAJ FINANCE": "BAJFINANCE", "BAJAJ FINSERV": "BAJAJFINSV", "MARUTI SUZUKI": "MARUTI",
    "KOTAK": "KOTAKBANK", "KOTAK BANK": "KOTAKBANK", "ULTRATECH": "ULTRACEMCO", "NESTLE": "NESTLEIND",
    "POWER GRID": "POWERGRID", "COAL INDIA": "COALINDIA", "SUN PHARMA": "SUNPHARMA",
    "TECH MAHINDRA": "TECHM", "INFOSYS": "INFY", "HCL": "HCLTECH", "ICICI": "ICICIBANK",
    "ICICI BANK": "ICICIBANK", "HDFC BANK": "HDFCBANK", "AXIS": "AXISBANK", "MAHINDRA": "M&M",
    "M AND M": "M&M", "MAX HEALTHCARE": "MAXHEALTH", "APOLLO": "APOLLOHOSP", "ADANI PORTS": "ADANIPORTS",
    "ADANI ENTERPRISES": "ADANIENT", "EICHER": "EICHERMOT", "ROYAL ENFIELD": "EICHERMOT",
    "TATA STEEL": "TATASTEEL", "TATA CONSUMER": "TATACONSUM", "SHRIRAM": "SHRIRAMFIN",
    "SHRIRAM FINANCE": "SHRIRAMFIN", "ASIAN PAINTS": "ASIANPAINT", "BHARAT ELECTRONICS": "BEL",
    "NIFTY 50": "NIFTY", "NIFTY50": "NIFTY", "GRASIM INDUSTRIES": "GRASIM", "HINDALCO INDUSTRIES": "HINDALCO",
}


def resolve(text, override_dir=None):
    """A ticker or company name -> one symbol entry, or raise DataError with suggestions."""
    raw = str(text or "").strip()
    if not raw:
        raise DataError("give an NSE symbol or company name, e.g. RELIANCE")
    t = raw.upper()
    for pre in ("NSE:", "NSE_EQ:", "BSE:"):
        if t.startswith(pre):
            t = t[len(pre):]
    for suf in (".NS", ".NSE", "-EQ"):
        if t.endswith(suf):
            t = t[:-len(suf)]
    t = t.replace("_", "-") if t not in ("M_M",) else "M&M"
    t = ALIASES.get(re.sub(r"\s+", " ", t.replace(".", "").replace("'", "")).strip(), t)
    uni = load_universe(override_dir)
    idx = uni["index"]
    if t in ("NIFTY", "NIFTY50", "NIFTY 50", "^NSEI", "NIFTY-50"):
        return dict(idx)
    for s in uni["stocks"]:
        if s["symbol"] == t:
            return dict(s, nifty50=True)
    for row in load_equities(override_dir):
        if row[0] == t:
            return dict(make_entry(row[0], row[1], row[2], row[3]), nifty50=False)
    hits = search(raw, limit=5, override_dir=override_dir)
    nifty_hits = [h for h in hits if h.get("nifty50")]
    if len(nifty_hits) == 1 and (len(hits) == 1 or hits[0] is nifty_hits[0]):
        return resolve(nifty_hits[0]["symbol"], override_dir)
    if len(hits) == 1 or (hits and _norm(hits[0]["name"]).startswith(_norm(raw)) and
                          (len(hits) < 2 or not _norm(hits[1]["name"]).startswith(_norm(raw)))):
        return resolve(hits[0]["symbol"], override_dir)
    if hits and _norm(hits[0]["symbol"]) == _norm(raw):
        return resolve(hits[0]["symbol"], override_dir)
    if hits:
        raise DataError("%r is ambiguous: %s" % (raw, ", ".join("%s (%s)" % (h["symbol"], h["name"]) for h in hits)))
    raise DataError("no NSE stock matches %r" % raw)


def search(q, limit=12, override_dir=None):
    """Nifty 50 first, then other NSE equities. Matches symbol prefix, then name words."""
    q = str(q or "").strip()
    if not q:
        return []
    nq = _norm(q)
    words = [w for w in re.split(r"\s+", q.upper()) if w]
    uni = load_universe(override_dir)
    scored = []
    seen = set()

    def score(sym, name, boost):
        ns, nn = _norm(sym), _norm(name)
        if ns == nq:
            return 100 + boost
        if ns.startswith(nq):
            return 80 + boost - len(ns) * 0.1
        if nn.startswith(nq):
            return 70 + boost
        if all(w in name.upper() or w in sym for w in words):
            return 50 + boost
        if nq and nq in nn:
            return 40 + boost
        return None

    rows = [(s["symbol"], s["name"], s, 10) for s in uni["stocks"]]
    rows.append((uni["index"]["symbol"], uni["index"]["name"], uni["index"], 12))
    for sym, name, ent, boost in rows:
        sc = score(sym, name, boost)
        if sc is not None:
            scored.append((sc, sym, name, True))
            seen.add(sym)
    for row in load_equities(override_dir):
        if row[0] in seen:
            continue
        sc = score(row[0], row[1], 0)
        if sc is not None:
            scored.append((sc, row[0], row[1].title(), False))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [{"symbol": s, "name": n, "nifty50": f} for _, s, n, f in scored[:limit]]


def refresh_universe(out_dir):
    """Rebuild nifty50.json and nse_equities.json.gz from NSE's constituent list and Upstox's
    instrument master. Run after an index rebalance (March and September)."""
    csv_text = http_get(NSE_NIFTY50_CSV, accept="text/csv,*/*", timeout=30).decode("utf-8", "replace")
    master = json.loads(http_get(UPSTOX_MASTER, accept="*/*", timeout=60).decode("utf-8", "replace"))
    return build_universe_files(csv_text, master, out_dir)


def build_universe_files(csv_text, master, out_dir):
    import csv
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    if len(rows) < 40:
        raise DataError("NSE's Nifty 50 list looks wrong (%d rows)" % len(rows))
    eq = [i for i in master if i.get("segment") == "NSE_EQ" and i.get("instrument_type") in ("EQ", "BE")]
    by_isin = {}
    for i in eq:
        if i.get("instrument_type") == "EQ" or i.get("isin") not in by_isin:
            by_isin[i.get("isin")] = i
    stocks = []
    for r in rows:
        isin = (r.get("ISIN Code") or "").strip()
        sym = (r.get("Symbol") or "").strip()
        inst = by_isin.get(isin)
        tick = round(float(inst.get("tick_size") or 5.0) / 100.0, 2) if inst else 0.05
        stocks.append(make_entry(sym, (r.get("Company Name") or sym).strip(), isin, tick,
                                 (r.get("Industry") or "").strip()))
    index = {"symbol": "NIFTY", "name": "Nifty 50 Index", "industry": "Index", "isin": "",
             "upstox": "NSE_INDEX|Nifty 50", "tv": "NSE:NIFTY", "yahoo": "^NSEI", "tick": 0.05, "is_index": True}
    uni = {"as_of": ist_now().date().isoformat(), "source": "NSE ind_nifty50list.csv + Upstox instrument master",
           "index": index, "stocks": sorted(stocks, key=lambda s: s["symbol"])}
    equities = sorted({(i["trading_symbol"], (i.get("name") or "").strip(), i.get("isin") or "",
                        round(float(i.get("tick_size") or 5.0) / 100.0, 2)) for i in eq})
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "nifty50.json"), "w", encoding="utf-8") as fh:
        json.dump(uni, fh, indent=1)
    with gzip.open(os.path.join(out_dir, "nse_equities.json.gz"), "wt", encoding="utf-8") as fh:
        json.dump([list(e) for e in equities], fh, separators=(",", ":"))
    _UNIVERSE.clear()
    _EQUITIES.clear()
    return uni


# ---------------------------------------------------------------- providers

def _parse_upstox(candles):
    out = []
    for c in candles or []:
        try:
            ts = int(datetime.datetime.fromisoformat(c[0]).timestamp())
            o, h, l, cl = float(c[1]), float(c[2]), float(c[3]), float(c[4])
            v = float(c[5] or 0)
        except (TypeError, ValueError, IndexError):
            continue
        out.append((ts, o, h, l, cl, v))
    out.sort()
    return out


def upstox_candles(path):
    doc = get_json(UPSTOX + path)
    if not isinstance(doc, dict) or doc.get("status") != "success":
        err = (doc.get("errors") or [{}])[0] if isinstance(doc, dict) else {}
        raise DataError("Upstox: %s" % (err.get("message") or "unexpected answer"))
    return _parse_upstox((doc.get("data") or {}).get("candles"))


def _q(key):
    return urllib.parse.quote(key, safe="")


def upstox_5m_range(key, d_from, d_to):
    return upstox_candles("/%s/minutes/5/%s/%s" % (_q(key), d_to.isoformat(), d_from.isoformat()))


def upstox_5m_today(key):
    return upstox_candles("/intraday/%s/minutes/5" % _q(key))


def upstox_daily_range(key, d_from, d_to):
    return upstox_candles("/%s/days/1/%s/%s" % (_q(key), d_to.isoformat(), d_from.isoformat()))


def upstox_daily_today(key):
    return upstox_candles("/intraday/%s/days/1" % _q(key))


def yahoo_chart(ysym, rng, interval):
    last = None
    for host in YAHOO_HOSTS:
        url = "https://%s.finance.yahoo.com/v8/finance/chart/%s?range=%s&interval=%s" % (
            host, urllib.parse.quote(ysym, safe=""), rng, interval)
        try:
            doc = get_json(url)
            break
        except DataError as e:
            last = e
    else:
        raise DataError("Yahoo: %s" % last)
    res = ((doc or {}).get("chart") or {}).get("result")
    if not res:
        err = ((doc or {}).get("chart") or {}).get("error") or {}
        raise DataError("Yahoo has no data for %s: %s" % (ysym, err.get("description") or "unknown"))
    r = res[0]
    q = ((r.get("indicators") or {}).get("quote") or [{}])[0] or {}
    out = []
    for i, ts in enumerate(r.get("timestamp") or []):
        try:
            o, h, l, c = q["open"][i], q["high"][i], q["low"][i], q["close"][i]
            v = (q.get("volume") or [0] * (i + 1))[i] or 0
        except (KeyError, IndexError, TypeError):
            continue
        if ts is None or None in (o, h, l, c):
            continue
        if interval == "1d":
            d = to_ist(ts).date()
            ts = int(datetime.datetime(d.year, d.month, d.day, tzinfo=IST).timestamp())
        out.append((int(ts), float(o), float(h), float(l), float(c), float(v)))
    out.sort()
    return out


# ---------------------------------------------------------------- the cache

def _merge(old, new):
    m = {b[0]: b for b in old}
    for b in new:
        m[b[0]] = b
    return [m[t] for t in sorted(m)]


def _round_bar(b):
    return [int(b[0]), round(b[1], 4), round(b[2], 4), round(b[3], 4), round(b[4], 4), int(b[5])]


class BarStore(object):
    """Fetch-once, top-up-later storage of 5-minute and daily bars, one gzip JSON file per symbol."""

    def __init__(self, cache_dir=None, provider="auto", offline=False):
        self.dir = cache_dir or os.environ.get("NSE_TM_CACHE") or os.path.join(
            os.path.expanduser("~"), ".cache", "nse-timemachine")
        self.provider = provider
        self.offline = offline
        self._locks = {}
        self._glock = threading.Lock()

    def _lock(self, name):
        with self._glock:
            return self._locks.setdefault(name, threading.Lock())

    def _path(self, sym, kind):
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", sym)
        return os.path.join(self.dir, "%s_%s.json.gz" % (safe, kind))

    def _load(self, sym, kind):
        p = self._path(sym, kind)
        if not os.path.exists(p):
            return {"bars": [], "meta": {}}
        try:
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                doc = json.load(fh)
            doc["bars"] = [tuple(b) for b in doc.get("bars") or []]
            doc.setdefault("meta", {})
            return doc
        except (OSError, ValueError):
            return {"bars": [], "meta": {}}

    def _save(self, sym, kind, doc):
        os.makedirs(self.dir, exist_ok=True)
        p = self._path(sym, kind)
        tmp = p + ".tmp"
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            json.dump({"bars": [_round_bar(b) for b in doc["bars"]], "meta": doc["meta"]}, fh,
                      separators=(",", ":"))
        os.replace(tmp, p)

    # -------------------------------------------------- 5-minute bars

    def bars_5m(self, entry, sessions=60, max_age=45, now=None, force=False):
        """5-minute bars covering at least `sessions` trading sessions before today, plus today's
        bars so far. Returns (bars, info). Network only for what the cache is missing."""
        sym = entry["symbol"]
        now = now or ist_now()
        today = now.date()
        with self._lock(sym + "5m"):
            doc = self._load(sym, "5m")
            meta = doc["meta"]
            bars = doc["bars"]
            info = {"provider": meta.get("provider") or "cache", "requests": 0, "cached": True}
            if self.offline:
                if not bars:
                    raise DataError("no cached bars for %s (offline)" % sym)
                info["provider"] = "cache (offline)"
                return bars, info
            want_from = today - datetime.timedelta(days=int(sessions * 1.48) + 12)
            yesterday = today - datetime.timedelta(days=1)
            checked = meta.get("hist_through")
            first_day = ist_date(bars[0][0]) if bars else None
            last_day = ist_date(bars[-1][0]) if bars else None
            ranges = []
            switch = bool(bars) and meta.get("provider") == "yahoo" and self.provider != "yahoo"
            if not bars or switch:
                ranges.append((want_from, yesterday))
            else:
                asked_from = meta.get("hist_from") or first_day.isoformat()
                if first_day > want_from + datetime.timedelta(days=3) and asked_from > want_from.isoformat():
                    ranges.append((want_from, first_day - datetime.timedelta(days=1)))
                start = min(last_day, datetime.date.fromisoformat(checked)) if checked else last_day
                if start <= yesterday and (not checked or checked < yesterday.isoformat()):
                    ranges.append((start, yesterday))
            today_due = (now.weekday() < 5 and now.hour * 60 + now.minute >= OPEN_MIN and
                         (force or now.timestamp() - float(meta.get("today_at") or 0) > max_age) and
                         not (meta.get("today_done") == today.isoformat()))
            new, errors, provider = [], [], meta.get("provider")
            if ranges or today_due:
                provider = None
                if self.provider in ("auto", "upstox"):
                    try:
                        new = self._upstox_5m(entry, ranges, today_due, info)
                        provider = "upstox"
                    except DataError as e:
                        errors.append(str(e))
                if provider is None and self.provider in ("auto", "yahoo"):
                    try:
                        new = yahoo_chart(entry["yahoo"], "60d", "5m")
                        info["requests"] += 1
                        provider = "yahoo"
                        bars = []          # Yahoo's 60 days replace the cache (different source)
                    except DataError as e:
                        errors.append(str(e))
                if provider is None:
                    if bars:
                        info.update(provider="cache (stale)", warning="; ".join(errors))
                        return bars, info
                    raise DataError("no price data for %s: %s" % (sym, "; ".join(errors)))
                info["cached"] = False
                if switch and provider == "upstox":
                    bars = []          # a full Upstox history replaces Yahoo's
                bars = _merge(bars, new)
                if ranges:
                    meta["hist_through"] = yesterday.isoformat()
                    first_asked = min(r[0] for r in ranges).isoformat()
                    meta["hist_from"] = min(first_asked, meta.get("hist_from") or first_asked)
                if today_due or provider == "yahoo":
                    meta["today_at"] = now.timestamp()
                    if now.hour * 60 + now.minute >= CLOSE_MIN + 10:
                        meta["today_done"] = today.isoformat()
                meta["provider"] = provider
                keep_from = int(datetime.datetime.combine(
                    today - datetime.timedelta(days=400), datetime.time(), IST).timestamp())
                bars = [b for b in bars if b[0] >= keep_from]
                doc["bars"] = bars
                self._save(sym, "5m", doc)
            info["provider"] = provider or info["provider"]
            return bars, info

    def _upstox_5m(self, entry, ranges, today_due, info):
        key = entry["upstox"]
        jobs = []
        for a, b in ranges:
            d = a
            while d <= b:
                e = min(b, d + datetime.timedelta(days=CHUNK_DAYS - 1))
                jobs.append(("range", d, e))
                d = e + datetime.timedelta(days=1)
        if today_due:
            jobs.append(("today", None, None))
        out = []

        def run(job):
            kind, a, b = job
            return upstox_5m_today(key) if kind == "today" else upstox_5m_range(key, a, b)
        with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, max(1, len(jobs)))) as ex:
            for res in ex.map(run, jobs):
                out.extend(res)
        info["requests"] += len(jobs)
        return out

    # -------------------------------------------------- daily bars

    def bars_daily(self, entry, years=3, now=None, force=False):
        sym = entry["symbol"]
        now = now or ist_now()
        today = now.date()
        with self._lock(sym + "1d"):
            doc = self._load(sym, "1d")
            meta, bars = doc["meta"], doc["bars"]
            info = {"provider": meta.get("provider") or "cache", "requests": 0, "cached": True}
            if self.offline:
                if not bars:
                    raise DataError("no cached daily bars for %s (offline)" % sym)
                return bars, info
            yesterday = today - datetime.timedelta(days=1)
            want_from = today - datetime.timedelta(days=int(365.25 * years))
            need_hist = not bars or (meta.get("hist_through") or "") < yesterday.isoformat()
            # a longer history than the cache holds (a backtest further back): fetch the older part once
            first_day = ist_date(bars[0][0]) if bars else None
            asked_from = meta.get("hist_from") or (first_day.isoformat() if first_day else "")
            need_back = (bool(bars) and first_day > want_from + datetime.timedelta(days=7)
                         and asked_from > want_from.isoformat() and meta.get("provider") != "yahoo")
            today_due = (now.weekday() < 5 and now.hour * 60 + now.minute >= OPEN_MIN and
                         (force or now.timestamp() - float(meta.get("today_at") or 0) > 120) and
                         meta.get("today_done") != today.isoformat())
            if not (need_hist or today_due or need_back):
                return bars, info
            new, provider, errors = [], None, []
            if self.provider in ("auto", "upstox"):
                try:
                    if need_back:
                        new.extend(upstox_daily_range(entry["upstox"], want_from, first_day - datetime.timedelta(days=1)))
                        info["requests"] += 1
                    if need_hist:
                        start = want_from if not bars else ist_date(bars[-1][0])
                        new.extend(upstox_daily_range(entry["upstox"], start, yesterday))
                        info["requests"] += 1
                    if today_due:
                        new.extend(upstox_daily_today(entry["upstox"]))
                        info["requests"] += 1
                    provider = "upstox"
                except DataError as e:
                    errors.append(str(e))
            if provider is None and self.provider in ("auto", "yahoo"):
                try:
                    new = yahoo_chart(entry["yahoo"], "%dy" % max(1, years), "1d")
                    info["requests"] += 1
                    bars, provider = [], "yahoo"
                except DataError as e:
                    errors.append(str(e))
            if provider is None:
                if bars:
                    info.update(provider="cache (stale)", warning="; ".join(errors))
                    return bars, info
                raise DataError("no daily data for %s: %s" % (sym, "; ".join(errors)))
            bars = _merge(bars, new)
            if need_hist:
                meta["hist_through"] = yesterday.isoformat()
            if provider == "upstox" and (need_back or not first_day):
                meta["hist_from"] = min(want_from.isoformat(), meta.get("hist_from") or want_from.isoformat())
            if today_due:
                meta["today_at"] = now.timestamp()
                if now.hour * 60 + now.minute >= CLOSE_MIN + 10:
                    meta["today_done"] = today.isoformat()
            meta["provider"] = provider
            doc["bars"] = bars
            self._save(sym, "1d", doc)
            info.update(provider=provider, cached=False)
            return bars, info

    # -------------------------------------------------- many symbols at once

    def prefetch(self, entries, sessions=60, daily=False, progress=None, now=None):
        """Fill the cache for many symbols in parallel. progress(done, total, symbol, error)."""
        total = len(entries)
        done = [0]
        lock = threading.Lock()
        errors = {}

        def one(ent):
            err = None
            try:
                self.bars_5m(ent, sessions=sessions, now=now)
                if daily:
                    self.bars_daily(ent, now=now)
            except DataError as e:
                err = str(e)
                errors[ent["symbol"]] = err
            with lock:
                done[0] += 1
                if progress:
                    progress(done[0], total, ent["symbol"], err)
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            list(ex.map(one, entries))
        return errors


def snapshot_from_bars(bars):
    """Last price, previous session close, change and today's closes from 5-minute bars."""
    if not bars:
        return None
    last = bars[-1]
    day = ist_date(last[0])
    prev = None
    today_closes = []
    for b in reversed(bars):
        d = ist_date(b[0])
        if d == day:
            today_closes.append(b[4])
        elif prev is None:
            prev = b[4]
            break
    today_closes.reverse()
    chg = (last[4] / prev - 1.0) * 100 if prev else None
    t = to_ist(last[0] + 300)
    return {"price": last[4], "prev_close": prev, "change_pct": round(chg, 2) if chg is not None else None,
            "date": day.isoformat(), "time": t.strftime("%H:%M"),
            "spark": [round(x, 2) for x in today_closes[::max(1, len(today_closes) // 40)]]}
