# ============================================================================
# HedGEX Historical Strategy Tester
# Replay any position or multi-leg strategy between two timestamps using
# Dhan rolling option data. Fetch is manual (button), results are cached.
#
#   Strike selection : ATM offset | Fixed strike | Closest premium
#   Expiry           : Weekly / Monthly, current / next / far, or explicit date
#   Entry / Exit     : date AND time for both
#   Output           : time-stamped buy/sell fills, P&L curve, daily table, CSV
#
# Access token: generated automatically with PIN + TOTP, shared by all users,
# renewed when less than 2 hours remain or when Dhan rejects it (401/403).
# Secrets are read from environment variables first, then .streamlit/secrets.toml
#   DHAN_CLIENT_ID, DHAN_PIN, DHAN_TOTP_SECRET
#   SUPABASE_URL, SUPABASE_KEY (optional: shares the token across instances)
# ============================================================================

import io
import json
import math
import os
import threading
import time
import zlib
from datetime import date, datetime, time as dtime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytz
import requests
import streamlit as st

try:
    import pyotp
    PYOTP_AVAILABLE = True
except ImportError:
    PYOTP_AVAILABLE = False
try:
    import ntplib
    NTP_AVAILABLE = True
except ImportError:
    NTP_AVAILABLE = False

st.set_page_config(page_title="HedGEX Historical Strategy Tester", page_icon="🧪",
                   layout="wide", initial_sidebar_state="expanded")

IST = pytz.timezone("Asia/Kolkata")

# ============================================================================
# SETTINGS
# ============================================================================
SYMBOLS = {
    # security_id from Dhan scrip master, lot size and strike gap
    "NIFTY":     {"id": 13, "lot": 75, "step": 50,  "weekly": True,  "base": 25800},
    "BANKNIFTY": {"id": 25, "lot": 30, "step": 100, "weekly": False, "base": 58000},
    "FINNIFTY":  {"id": 27, "lot": 65, "step": 50,  "weekly": False, "base": 27500},
}
# NSE moved index expiries from Thursday to Tuesday. Change here if you need
# a different switch date for older back tests.
EXPIRY_ERA_CUTOFF = date(2025, 9, 1)
MAX_OFFSET = 10              # Dhan serves ATM-10 .. ATM+10 for index options
DHAN_MIN_INTERVAL = 0.25     # about 4 calls per second, inside the 5/s Data API limit
TOKEN_REFRESH_MARGIN = timedelta(hours=2)
TOKEN_COOLDOWN_SEC = 60


def _cfg(name: str, default: str = "") -> str:
    """Environment variable first (Render), then Streamlit secrets."""
    v = os.environ.get(name)
    if v:
        return v
    try:
        v = st.secrets.get(name, None)
        if v:
            return str(v)
    except Exception:
        pass
    return default


# ============================================================================
# CLOCK
# ============================================================================
@st.cache_resource
def _ntp_state() -> dict:
    return {"offset": 0.0, "last": 0.0}


def _ntp_offset() -> float:
    """Seconds to add to the system clock. TOTP codes fail if the clock drifts."""
    st_ = _ntp_state()
    if not NTP_AVAILABLE:
        return 0.0
    if time.time() - st_["last"] > 3600:
        for srv in ("time.cloudflare.com", "pool.ntp.org", "time.google.com"):
            try:
                st_["offset"] = ntplib.NTPClient().request(srv, version=3, timeout=3).offset
                break
            except Exception:
                continue
        st_["last"] = time.time()
    return st_["offset"]


def now_ist() -> datetime:
    return datetime.fromtimestamp(time.time() + _ntp_offset(), tz=pytz.UTC).astimezone(IST)


# ============================================================================
# DHAN ACCESS TOKEN: AUTOMATIC GENERATION, SHARING AND RENEWAL
# ============================================================================
def _jwt_expiry(token: str) -> Optional[datetime]:
    try:
        import base64
        p = str(token).split(".")[1]
        p += "=" * (-len(p) % 4)
        return datetime.fromtimestamp(json.loads(base64.urlsafe_b64decode(p))["exp"], tz=IST)
    except Exception:
        return None


def _parse_expiry(v) -> datetime:
    try:
        dt = datetime.fromisoformat(str(v).replace("Z", ""))
        return IST.localize(dt) if dt.tzinfo is None else dt
    except Exception:
        return now_ist() + timedelta(hours=23)


@st.cache_resource
def _token_store() -> dict:
    """One store per server process, shared by every user and every rerun."""
    return {"lock": threading.Lock(), "token": None, "expiry": None, "source": "NONE",
            "generated_at": None, "last_attempt": None, "last_error": ""}


class SharedToken:
    """Optional Supabase copy of the token, so several app instances use one login."""
    PATH = "_auth/dhan_token.json"

    def __init__(self):
        self.url = _cfg("SUPABASE_URL").rstrip("/")
        self.key = _cfg("SUPABASE_SERVICE_KEY") or _cfg("SUPABASE_KEY")
        self.bucket = _cfg("SUPABASE_CACHE_BUCKET", "hedgex-cache") or "hedgex-cache"

    @property
    def enabled(self) -> bool:
        return bool(self.url and self.key)

    def _h(self, ctype=None, upsert=False):
        h = {"Authorization": f"Bearer {self.key}", "apikey": self.key}
        if ctype:
            h["Content-Type"] = ctype
        if upsert:
            h["x-upsert"] = "true"
        return h

    def load(self):
        if not self.enabled:
            return None, None
        try:
            r = requests.get(f"{self.url}/storage/v1/object/authenticated/{self.bucket}/{self.PATH}",
                             headers=self._h(), timeout=15)
            if r.status_code != 200:
                return None, None
            d = r.json()
            tok = d.get("accessToken")
            if not tok:
                return None, None
            exp = _parse_expiry(d["expiryTime"]) if d.get("expiryTime") else _jwt_expiry(tok)
            return tok, exp
        except Exception:
            return None, None

    def save(self, token: str, expiry: datetime, source: str) -> bool:
        if not self.enabled or not token:
            return False
        body = json.dumps({"accessToken": token,
                           "expiryTime": expiry.strftime("%Y-%m-%dT%H:%M:%S") if expiry else "",
                           "source": source, "updatedAt": now_ist().isoformat()})
        try:
            for attempt in range(2):
                r = requests.post(f"{self.url}/storage/v1/object/{self.bucket}/{self.PATH}",
                                  headers=self._h("application/json", upsert=True), data=body, timeout=15)
                if r.status_code in (200, 201):
                    return True
                if attempt == 0:   # first use: create the private bucket
                    requests.post(f"{self.url}/storage/v1/bucket", headers=self._h("application/json"),
                                  json={"id": self.bucket, "name": self.bucket, "public": False}, timeout=15)
        except Exception:
            pass
        return False


def get_token(force: bool = False) -> str:
    """
    Valid access token, generated with PIN + TOTP when needed.
    force=True renews immediately (used after Dhan rejects the token).
    """
    store = _token_store()
    with store["lock"]:
        now = now_ist()
        has = bool(store["token"] and store["expiry"])
        fresh = has and (store["expiry"] - TOKEN_REFRESH_MARGIN) > now
        if fresh and not force:
            return store["token"]

        la = store["last_attempt"]
        if la and (now - la).total_seconds() < TOKEN_COOLDOWN_SEC:
            return store["token"] or _cfg("DHAN_ACCESS_TOKEN")
        store["last_attempt"] = now

        # 1) token already published by another instance
        sh = SharedToken()
        s_tok, s_exp = sh.load()
        if s_tok and s_exp and s_exp > now + timedelta(minutes=10) and not (force and s_tok == store["token"]):
            store.update(token=s_tok, expiry=s_exp, source="SHARED", generated_at=now, last_error="")
            return s_tok

        # 2) generate a new one with TOTP
        cid, pin, secret = _cfg("DHAN_CLIENT_ID"), _cfg("DHAN_PIN"), _cfg("DHAN_TOTP_SECRET")
        if not PYOTP_AVAILABLE:
            store["last_error"] = "pyotp is not installed. Add pyotp to requirements.txt."
        elif not all([cid, pin, secret]):
            store["last_error"] = "DHAN_CLIENT_ID, DHAN_PIN or DHAN_TOTP_SECRET is not set."
        else:
            try:
                code = pyotp.TOTP(secret.strip().replace(" ", "")).at(time.time() + _ntp_offset())
                r = requests.post("https://auth.dhan.co/app/generateAccessToken",
                                  params={"dhanClientId": cid, "pin": pin, "totp": code}, timeout=15)
                if r.status_code == 200 and r.json().get("accessToken"):
                    d = r.json()
                    store.update(token=d["accessToken"], expiry=_parse_expiry(d.get("expiryTime", "")),
                                 source="AUTO_TOTP", generated_at=now, last_error="")
                    sh.save(store["token"], store["expiry"], "AUTO_TOTP")
                    return store["token"]
                store["last_error"] = f"Dhan login HTTP {r.status_code}: {r.text[:200]}"
            except Exception as e:
                store["last_error"] = f"Dhan login error: {e}"

        # 3) failure: keep a still valid token, else optional fixed token
        if has and store["expiry"] > now:
            return store["token"]
        fb = _cfg("DHAN_ACCESS_TOKEN")
        if fb:
            store.update(token=fb, expiry=_jwt_expiry(fb) or now + timedelta(hours=23), source="FALLBACK")
        return fb


def token_status() -> dict:
    get_token()
    s = _token_store()
    exp = s["expiry"]
    return {"source": s["source"], "expiry": exp.strftime("%d %b %H:%M IST") if exp else "unknown",
            "error": s["last_error"], "ok": s["source"] in ("AUTO_TOTP", "SHARED") and not s["last_error"]}


# ============================================================================
# DHAN ROLLING OPTION CLIENT (rate limited, retries, auto token renewal)
# ============================================================================
@st.cache_resource
def _net_store() -> dict:
    return {"lock": threading.Lock(), "next": 0.0, "calls": 0, "last_error": ""}


def _wait_slot():
    s = _net_store()
    with s["lock"]:
        now = time.monotonic()
        wait = max(0.0, s["next"] - now)
        s["next"] = max(now, s["next"]) + DHAN_MIN_INTERVAL
    if wait > 0:
        time.sleep(wait)


def _auth_failed(r) -> bool:
    return r.status_code in (401, 403) or "DH-901" in (r.text or "")[:500]


def dhan_rolling(symbol: str, day: str, strike: str, opt: str, interval: str,
                 flag: str, code: int) -> dict:
    """
    One day of bars for one rolling strike. Returns the 'data' dict ({} when Dhan has none).
    Raises RuntimeError for problems that should not be cached (auth, rate limit, network).
    """
    cfg = SYMBOLS[symbol]
    payload = {"exchangeSegment": "NSE_FNO", "interval": interval, "securityId": cfg["id"],
               "instrument": "OPTIDX", "expiryFlag": flag, "expiryCode": code,
               "strike": strike, "drvOptionType": opt,
               "requiredData": ["open", "high", "low", "close", "volume", "oi", "iv", "strike", "spot"],
               "fromDate": day, "toDate": day}   # Dhan allows one day per request
    s = _net_store()
    renewed = False
    for k in range(4):
        _wait_slot()
        s["calls"] += 1
        tok = get_token()
        if not tok:
            raise RuntimeError("No Dhan access token. " + (_token_store()["last_error"] or "Check the Dhan secrets."))
        headers = {"access-token": tok, "dhanClientId": _cfg("DHAN_CLIENT_ID", "1100480354"),
                   "Content-Type": "application/json"}
        try:
            r = requests.post("https://api.dhan.co/v2/charts/rollingoption", headers=headers,
                              json=payload, timeout=25)
        except Exception as e:
            s["last_error"] = f"network: {str(e)[:120]}"
            time.sleep(min(2 ** k, 6))
            continue
        if r.status_code == 200:
            try:
                return r.json().get("data", {}) or {}
            except Exception:
                continue
        txt = (r.text or "")[:300]
        if "DH-902" in txt:
            raise RuntimeError("This Dhan account has no Data API access (DH-902).")
        if _auth_failed(r):
            if renewed:
                raise RuntimeError(f"Dhan rejected the token twice: {txt[:120]}")
            get_token(force=True)
            renewed = True
            continue
        if r.status_code == 429 or r.status_code >= 500 or "DH-904" in txt:
            s["last_error"] = f"HTTP {r.status_code}: {txt[:120]}"
            time.sleep(min(1.5 * 2 ** k, 8))
            continue
        return {}   # 4xx such as no data for this strike or a holiday
    raise RuntimeError(s["last_error"] or "Dhan did not respond.")


# ============================================================================
# EXPIRY CALENDAR
# ============================================================================
def expiry_weekday(d: date) -> int:
    return 1 if d >= EXPIRY_ERA_CUTOFF else 3   # Tuesday after the switch, else Thursday


def _last_weekday(y: int, m: int, wd: int) -> date:
    last = (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1))
    while last.weekday() != wd:
        last -= timedelta(days=1)
    return last


def expiry_list(flag: str, d: date, n: int = 6) -> List[date]:
    """The next n expiries on or after d, as Dhan counts them (code 1 is the first)."""
    out: List[date] = []
    if flag == "WEEK":
        e = d
        while e.weekday() != expiry_weekday(e):
            e += timedelta(days=1)
        while len(out) < n:
            out.append(e)
            e += timedelta(days=7)
    else:
        y, m = d.year, d.month
        while len(out) < n:
            e = _last_weekday(y, m, expiry_weekday(date(y, m, 1)))
            if e >= d:
                out.append(e)
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def code_for_day(flag: str, day: date, expiry: date) -> Optional[int]:
    """Dhan expiryCode that points at `expiry` when queried for `day`."""
    lst = expiry_list(flag, day, n=8)
    return lst.index(expiry) + 1 if expiry in lst else None


# ============================================================================
# SIMULATED SOURCE (same response shape as Dhan, no API needed)
# ============================================================================
def _norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _bs(opt: str, S, K, T, sig, r=0.07):
    if T <= 0:
        return max(S - K, 0.0) if opt == "CALL" else max(K - S, 0.0)
    d1 = (math.log(S / K) + (r + sig * sig / 2) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    if opt == "CALL":
        return S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
    return K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1)


_SIM_MEMO: Dict[Tuple[str, str], Tuple[np.ndarray, float]] = {}


def _sim_day(symbol: str, day: date) -> Tuple[np.ndarray, float]:
    last = SYMBOLS[symbol]["base"]
    res = None
    d = date(2026, 9, 1)
    while d <= day:
        if d.weekday() < 5:
            key = (symbol, d.isoformat())
            if key not in _SIM_MEMO:
                rs = np.random.default_rng(zlib.crc32(f"{symbol}{d.isoformat()}".encode()))
                a = np.empty(376)
                s = last * (1 + 0.004 * rs.standard_normal())
                a[0] = s
                sd = 0.13 / math.sqrt(375 * 252)
                a[1:] = s * np.exp(np.cumsum(sd * rs.standard_normal(375)))
                _SIM_MEMO[key] = (a, 0.115 + 0.045 * rs.random())
            last = _SIM_MEMO[key][0][375]
            res = _SIM_MEMO[key]
        d += timedelta(days=1)
    return res


def sim_rolling(symbol: str, day: str, strike: str, opt: str, interval: str,
                flag: str, code: int) -> dict:
    d = date.fromisoformat(day)
    if d.weekday() >= 5:
        return {}
    cfg = SYMBOLS[symbol]
    step = cfg["step"]
    off = 0 if strike == "ATM" else int(strike.replace("ATM", ""))
    if abs(off) > MAX_OFFSET:
        return {}
    exp = expiry_list(flag, d)[code - 1]
    exp_dt = datetime.combine(exp, dtime(15, 30))
    path, ivd = _sim_day(symbol, d)
    iv_min = int(interval) if interval.isdigit() else 375
    side = "ce" if opt == "CALL" else "pe"
    out = {k: [] for k in ("timestamp", "open", "high", "low", "close", "volume", "oi", "iv", "strike", "spot")}
    for k in range(0, 375, iv_min):
        k2 = min(k + iv_min, 375)
        spot = float(path[k])
        atm = round(spot / step) * step
        K = atm + off * step
        t0 = datetime.combine(d, dtime(9, 15)) + timedelta(minutes=k)
        t1 = datetime.combine(d, dtime(9, 15)) + timedelta(minutes=k2)

        def px(S, t):
            T = max(0.0, (exp_dt - t).total_seconds() / (365 * 86400))
            sig = max(0.07, ivd * (1 + 0.12 * math.exp(-k / 45)) - 1.2 * (K - S) / S)
            return max(0.05, round(_bs(opt, S, K, T, sig) / 0.05) * 0.05)

        o, c = px(spot, t0), px(float(path[k2]), t1)
        out["timestamp"].append(int(IST.localize(t0).timestamp()))
        out["open"].append(o); out["close"].append(c)
        out["high"].append(max(o, c)); out["low"].append(min(o, c))
        out["volume"].append(1000); out["oi"].append(100000)
        out["iv"].append(round(ivd * 100, 2)); out["strike"].append(K); out["spot"].append(spot)
    return {side: out}


# ============================================================================
# CACHED FETCH + PARSING
# ============================================================================
@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=4000)
def fetch_cached(source: str, symbol: str, day: str, strike: str, opt: str,
                 interval: str, flag: str, code: int) -> dict:
    fn = sim_rolling if source == "sim" else dhan_rolling
    return fn(symbol, day, strike, opt, interval, flag, code)


def to_frame(data: dict, opt: str) -> pd.DataFrame:
    side = "ce" if opt == "CALL" else "pe"
    d = (data or {}).get(side) or {}
    ts = d.get("timestamp") or []
    cols = ["ts", "spot", "strike", "open", "close"]
    if not ts:
        return pd.DataFrame(columns=cols)
    n = len(ts)

    def arr(k):
        a = list(d.get(k) or [])
        return (a + [np.nan] * n)[:n]
    df = pd.DataFrame({
        "ts": pd.to_datetime(ts, unit="s", utc=True).tz_convert(IST).tz_localize(None),
        "spot": arr("spot"), "strike": arr("strike"), "open": arr("open"), "close": arr("close"),
    })
    return df.dropna(subset=["strike"]).assign(strike=lambda x: x["strike"].astype(int))


def strike_str(off: int) -> str:
    return "ATM" if off == 0 else f"ATM{off:+d}"


# ============================================================================
# REPLAY ENGINE
# ============================================================================
class ReplayError(Exception):
    pass


def run_replay(cfg: dict, legs: pd.DataFrame, log) -> dict:
    sym = cfg["symbol"]
    sc = SYMBOLS[sym]
    step, lot = sc["step"], sc["lot"]
    flag, interval, src, fill = cfg["flag"], cfg["interval"], cfg["source"], cfg["fill"]
    entry_dt = datetime.combine(cfg["entry_date"], cfg["entry_time"])
    exit_dt = datetime.combine(cfg["exit_date"], cfg["exit_time"])
    if exit_dt <= entry_dt:
        raise ReplayError("Exit must be later than entry.")
    if cfg["entry_date"].weekday() >= 5 or cfg["exit_date"].weekday() >= 5:
        raise ReplayError("Entry and exit dates must be trading days.")

    expiry = cfg["expiry_override"] or expiry_list(flag, cfg["entry_date"])[cfg["code"] - 1]
    if expiry < cfg["entry_date"]:
        raise ReplayError(f"Expiry {expiry} is before the entry date.")
    capped = False
    exp_close = datetime.combine(expiry, dtime(15, 30))
    if exit_dt > exp_close:
        exit_dt, capped = exp_close, True

    calls0 = _net_store()["calls"]

    # 1) ATM call bars for each day give spot, the ATM strike per bar and the time grid
    days = [cfg["entry_date"] + timedelta(days=i)
            for i in range((exit_dt.date() - cfg["entry_date"]).days + 1)]
    days = [d for d in days if d.weekday() < 5]
    frames: Dict[date, Tuple[int, pd.DataFrame]] = {}
    skipped = []
    for d in days:
        code_d = code_for_day(flag, d, expiry)
        if code_d is None:
            skipped.append(f"{d} (expiry already passed)")
            continue
        log(f"{d}: fetching ATM bars")
        df = to_frame(fetch_cached(src, sym, d.isoformat(), "ATM", "CALL", interval, flag, code_d), "CALL")
        if df.empty:
            skipped.append(f"{d} (no data, holiday?)")
            continue
        df = df[(df["ts"] >= entry_dt) & (df["ts"] <= exit_dt)].reset_index(drop=True)
        if len(df):
            frames[d] = (code_d, df)
    if cfg["entry_date"] not in frames:
        raise ReplayError("No bars on the entry date at or after the entry time. Check the date, the time and the interval.")
    grid = pd.concat([f for _, f in frames.values()]).sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    if len(grid) < 2:
        raise ReplayError("Fewer than two bars between entry and exit. Widen the window.")
    entry_bar = grid.iloc[0]
    atm_entry = int(entry_bar["strike"])

    # 2) resolve each leg to an absolute strike at the entry bar
    resolved = []
    for i, row in legs.reset_index(drop=True).iterrows():
        opt = "CALL" if row["Type"] == "CE" else "PE"
        mode, val = row["Selection"], float(row["Value"])
        if mode == "ATM offset":
            K = atm_entry + int(round(val)) * step
            label = strike_str(int(round(val)))
        elif mode == "Fixed strike":
            K = int(round(val / step)) * step
            label = f"{K}"
        else:   # closest premium
            log(f"Leg {i + 1}: scanning strikes for premium near {val:g}")
            best = None
            code0 = frames[cfg["entry_date"]][0]
            for off in range(-MAX_OFFSET, MAX_OFFSET + 1):
                f = to_frame(fetch_cached(src, sym, cfg["entry_date"].isoformat(), strike_str(off), opt,
                                          interval, flag, code0), opt)
                f = f[f["ts"] == entry_bar["ts"]]
                if len(f):
                    p = float(f.iloc[0][fill])
                    if best is None or abs(p - val) < abs(best[1] - val):
                        best = (int(f.iloc[0]["strike"]), p)
            if best is None:
                raise ReplayError(f"Leg {i + 1}: no strike returned prices at the entry bar.")
            K, label = best[0], f"~{val:g}"
        resolved.append({"i": i, "act": row["Action"], "opt": opt, "type": row["Type"], "K": int(K),
                         "lots": int(row["Lots"]), "sel": label})

    # 3) price series for each leg: pull exactly the rolling offsets that cover the strike each day
    price = {}
    missing = {}
    for L in resolved:
        parts = []
        for d, (code_d, atm_df) in frames.items():
            offs = sorted(set(((L["K"] - atm_df["strike"]) / step).round().astype(int)))
            for off in offs:
                if abs(off) > MAX_OFFSET:
                    continue
                log(f"Leg {L['i'] + 1} {L['K']} {L['type']}: {d} {strike_str(off)}")
                f = to_frame(fetch_cached(src, sym, d.isoformat(), strike_str(off), L["opt"],
                                          interval, flag, code_d), L["opt"])
                f = f[f["strike"] == L["K"]]
                if len(f):
                    parts.append(f[["ts", fill]])
        if not parts:
            raise ReplayError(f"No price data for leg {L['i'] + 1} ({L['K']} {L['type']}). "
                              f"The strike may be outside ATM±{MAX_OFFSET} on some days.")
        s = pd.concat(parts).drop_duplicates("ts").set_index("ts")[fill]
        full = s.reindex(grid["ts"])
        missing[L["i"]] = int(full.isna().sum())
        price[L["i"]] = full.ffill().bfill().to_numpy(dtype=float)

    # 4) P&L path
    for L in resolved:
        L["qty"] = L["lots"] * lot
        L["sign"] = 1 if L["act"] == "BUY" else -1
        L["prices"] = price[L["i"]]
        L["name"] = f"{sym} {L['K']} {L['type']} {expiry.strftime('%d %b')}"
    pnl = np.zeros(len(grid))
    for L in resolved:
        pnl += L["sign"] * (L["prices"] - L["prices"][0]) * L["qty"]

    return {"cfg": cfg, "grid": grid, "legs": resolved, "pnl": pnl, "expiry": expiry, "capped": capped,
            "skipped": skipped, "missing": missing, "calls": _net_store()["calls"] - calls0 if src == "live" else 0,
            "atm_entry": atm_entry}


# ============================================================================
# RESULT TABLES AND CHARTS
# ============================================================================
def money(v: float) -> str:
    # Indian digit grouping
    n = f"{int(round(abs(v)))}"
    if len(n) > 3:
        head, tail = n[:-3], n[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:]); head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts + [tail])
    else:
        s = n
    return ("-" if v < 0 else "") + "₹" + s


def fills_table(R: dict) -> pd.DataFrame:
    g = R["grid"]
    t0, t1 = g.iloc[0]["ts"], g.iloc[-1]["ts"]
    rows = []
    for L in R["legs"]:
        rows.append({"Date": t0.strftime("%Y-%m-%d"), "Time": t0.strftime("%H:%M"), "Event": "Entry",
                     "Action": L["act"], "Instrument": L["name"], "Selection": L["sel"],
                     "Qty": L["qty"], "Price": round(L["prices"][0], 2)})
        rows.append({"Date": t1.strftime("%Y-%m-%d"), "Time": t1.strftime("%H:%M"), "Event": "Exit",
                     "Action": "SELL" if L["act"] == "BUY" else "BUY", "Instrument": L["name"],
                     "Selection": L["sel"], "Qty": L["qty"], "Price": round(L["prices"][-1], 2)})
    df = pd.DataFrame(rows)
    df["Value"] = (df["Price"] * df["Qty"]).round(0)
    df["_o"] = (df["Event"] == "Exit").astype(int)
    return df.sort_values(["Date", "Time", "_o"]).drop(columns="_o").reset_index(drop=True)


def leg_pnl_table(R: dict) -> pd.DataFrame:
    return pd.DataFrame([{
        "Action": L["act"], "Instrument": L["name"], "Selection": L["sel"], "Lots": L["lots"],
        "Entry": round(L["prices"][0], 2), "Exit": round(L["prices"][-1], 2),
        "P&L (₹)": round(L["sign"] * (L["prices"][-1] - L["prices"][0]) * L["qty"], 0)} for L in R["legs"]])


def daily_table(R: dict) -> pd.DataFrame:
    g = R["grid"].copy()
    g["pnl"] = R["pnl"]
    g["day"] = g["ts"].dt.date
    rows, prev = [], 0.0
    for d, x in g.groupby("day"):
        close = float(x["pnl"].iloc[-1])
        rows.append({"Date": d, "Bars": len(x), "Spot open": round(x["spot"].iloc[0], 2),
                     "Spot close": round(x["spot"].iloc[-1], 2), "P&L high": round(x["pnl"].max(), 0),
                     "P&L low": round(x["pnl"].min(), 0), "P&L close": round(close, 0),
                     "Day change": round(close - prev, 0)})
        prev = close
    return pd.DataFrame(rows)


def bars_table(R: dict) -> pd.DataFrame:
    df = pd.DataFrame({"Time": R["grid"]["ts"], "Spot": R["grid"]["spot"].round(2)})
    for L in R["legs"]:
        df[f"{L['act'][0]} {L['K']} {L['type']}"] = L["prices"].round(2)
    df["P&L"] = R["pnl"].round(0)
    return df


def make_chart(R: dict, mode: str) -> go.Figure:
    g = R["grid"]
    x = g["ts"]
    fig = go.Figure()
    if mode == "Combined P&L":
        col = "#10b981" if R["pnl"][-1] >= 0 else "#ef4444"
        fig.add_trace(go.Scatter(x=x, y=R["pnl"], mode="lines", name="P&L", line=dict(color=col, width=2),
                                 fill="tozeroy", fillcolor="rgba(16,185,129,0.10)" if R["pnl"][-1] >= 0 else "rgba(239,68,68,0.10)",
                                 hovertemplate="%{x|%d %b %H:%M}<br>₹%{y:,.0f}<extra></extra>"))
        fig.add_hline(y=0, line_color="#94a3b8", line_width=1)
        ys = [R["pnl"][0], R["pnl"][-1]]
    elif mode == "Leg prices":
        for L in R["legs"]:
            fig.add_trace(go.Scatter(x=x, y=L["prices"], mode="lines", name=f"{L['act'].lower()} {L['K']} {L['type']}",
                                     hovertemplate="%{x|%d %b %H:%M}<br>₹%{y:,.2f}<extra></extra>"))
        ys = [R["legs"][0]["prices"][0], R["legs"][0]["prices"][-1]]
    else:
        fig.add_trace(go.Scatter(x=x, y=g["spot"], mode="lines", name=R["cfg"]["symbol"],
                                 line=dict(color="#3b82f6", width=2),
                                 hovertemplate="%{x|%d %b %H:%M}<br>%{y:,.2f}<extra></extra>"))
        ys = [g["spot"].iloc[0], g["spot"].iloc[-1]]
    fig.add_trace(go.Scatter(x=[x.iloc[0], x.iloc[-1]], y=ys, mode="markers+text", text=["Entry", "Exit"],
                             textposition=["top right", "top left"], marker=dict(size=10, color="#f59e0b",
                             line=dict(color="#0a0e17", width=2)), showlegend=False, hoverinfo="skip"))
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[15.5, 9.25], pattern="hour")],
                     showgrid=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.18)")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.08), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)")
    return fig


# ============================================================================
# UI
# ============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
[data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace; }
</style>""", unsafe_allow_html=True)

TEMPLATES = {
    "Short straddle":   [("SELL", "CE", "ATM offset", 0), ("SELL", "PE", "ATM offset", 0)],
    "Short strangle":   [("SELL", "CE", "ATM offset", 3), ("SELL", "PE", "ATM offset", -3)],
    "Long straddle":    [("BUY", "CE", "ATM offset", 0), ("BUY", "PE", "ATM offset", 0)],
    "Bull call spread": [("BUY", "CE", "ATM offset", 0), ("SELL", "CE", "ATM offset", 4)],
    "Iron condor":      [("SELL", "CE", "ATM offset", 3), ("SELL", "PE", "ATM offset", -3),
                         ("BUY", "CE", "ATM offset", 6), ("BUY", "PE", "ATM offset", -6)],
    "Single leg":       [("BUY", "CE", "ATM offset", 0)],
}


def legs_df(rows) -> pd.DataFrame:
    return pd.DataFrame([{"Action": a, "Type": t, "Selection": m, "Value": float(v), "Lots": 1} for a, t, m, v in rows])


if "legs" not in st.session_state:
    st.session_state["legs"] = legs_df(TEMPLATES["Short straddle"])
if "res" not in st.session_state:
    st.session_state["res"] = None

st.title("🧪 HedGEX Historical Strategy Tester")
st.caption("Replay a position or strategy between any two timestamps. Data is fetched only when you press the button.")

with st.sidebar:
    source_label = st.radio("Data source", ["Live (Dhan)", "Simulated (no API)"], horizontal=True,
                            help="Simulated uses generated prices in the same shape as Dhan. Use it to test the layout.")
    source = "live" if source_label.startswith("Live") else "sim"

    if source == "live":
        with st.expander("Dhan connection", expanded=False):
            s = token_status()
            st.write(f"Token source: **{s['source']}**")
            st.write(f"Valid until: **{s['expiry']}**")
            if s["error"]:
                st.warning(s["error"])
            elif s["ok"]:
                st.success("Token is active and renews itself.")
            if st.button("Renew token now"):
                get_token(force=True)
                st.rerun()

    st.subheader("1. Underlying and expiry")
    symbol = st.selectbox("Underlying", list(SYMBOLS))
    weekly_ok = SYMBOLS[symbol]["weekly"]
    flag_label = st.radio("Expiry type", ["Weekly", "Monthly"] if weekly_ok else ["Monthly"], horizontal=True)
    flag = "WEEK" if flag_label == "Weekly" else "MONTH"
    if not weekly_ok:
        st.caption("Weekly expiries are available for NIFTY only.")
    code = st.selectbox("Expiry to trade", [1, 2, 3], format_func=lambda c: {1: "Current (nearest to entry date)", 2: "Next", 3: "Far"}[c])
    override = st.checkbox("Pick the expiry date myself")
    expiry_override = st.date_input("Expiry date", value=date(2026, 12, 1)) if override else None

    st.subheader("2. Entry and exit")
    c1, c2 = st.columns(2)
    entry_date = c1.date_input("Entry date", value=date(2026, 11, 30), max_value=date.today())
    entry_time = c2.time_input("Entry time", value=dtime(9, 20), step=60)
    exit_date = c1.date_input("Exit date", value=date(2026, 12, 1), max_value=date.today())
    exit_time = c2.time_input("Exit time", value=dtime(13, 30), step=60)
    interval = st.selectbox("Bar interval", ["1", "5", "15", "25", "60"], index=1,
                            format_func=lambda v: f"{v} minute" + ("s" if v != "1" else ""))
    fill = st.radio("Fill price", ["open", "close"], horizontal=True, format_func=str.capitalize,
                    help="Open is the price at the bar time. Close is the price at the end of that bar.")
    resolved_exp = expiry_override or expiry_list(flag, entry_date)[code - 1]
    st.caption(f"Expiry used: **{resolved_exp.strftime('%a %d %b %Y')}**")

    st.subheader("3. Legs")
    tpl = st.selectbox("Start from a template", ["Choose a template"] + list(TEMPLATES))
    if tpl != "Choose a template" and st.session_state.get("_tpl") != tpl:
        st.session_state["legs"] = legs_df(TEMPLATES[tpl])
        st.session_state["_tpl"] = tpl
        st.session_state.pop("legs_editor", None)
    edited = st.data_editor(
        st.session_state["legs"], key="legs_editor", num_rows="dynamic", width="stretch", hide_index=True,
        column_config={
            "Action": st.column_config.SelectboxColumn(options=["BUY", "SELL"], required=True),
            "Type": st.column_config.SelectboxColumn(options=["CE", "PE"], required=True),
            "Selection": st.column_config.SelectboxColumn(options=["ATM offset", "Fixed strike", "Closest premium"], required=True),
            "Value": st.column_config.NumberColumn(help="ATM offset: steps from ATM (CE +3 is above spot). Fixed strike: the strike. Closest premium: target price in ₹.", required=True),
            "Lots": st.column_config.NumberColumn(min_value=1, step=1, required=True)})
    st.caption("ATM+n is n strikes above spot at entry, ATM-n below. Strikes are fixed at entry and held until exit.")

    go_btn = st.button("Fetch and replay", type="primary", width="stretch")

if go_btn:
    legs = edited.dropna().copy()
    legs["Lots"] = legs["Lots"].astype(int)
    if legs.empty:
        st.error("Add at least one leg.")
    else:
        cfg = dict(symbol=symbol, flag=flag, code=code, expiry_override=expiry_override, entry_date=entry_date,
                   entry_time=entry_time, exit_date=exit_date, exit_time=exit_time, interval=interval,
                   fill=fill, source=source)
        status = st.status("Fetching data", expanded=True)
        try:
            R = run_replay(cfg, legs, lambda m: status.write(m))
            status.update(label=f"Loaded {len(R['grid'])} bars", state="complete", expanded=False)
            st.session_state["res"] = R
        except ReplayError as e:
            status.update(label="Could not run", state="error")
            st.error(str(e))
        except RuntimeError as e:
            status.update(label="Dhan request failed", state="error")
            st.error(f"{e} Nothing was cached for the failed request, so you can press the button again.")

R = st.session_state["res"]
if R is None:
    st.info("Set the strategy in the sidebar and press **Fetch and replay**.")
    st.stop()

cfgR = R["cfg"]
pnl = R["pnl"]
peak, dd = -1e18, 0.0
for v in pnl:
    peak = max(peak, v)
    dd = min(dd, v - peak)
net = sum(-L["sign"] * L["prices"][0] * L["qty"] for L in R["legs"])
g = R["grid"]

if R["capped"]:
    st.warning("The contract expires before your exit time, so the position closes at expiry.")
if R["skipped"]:
    st.caption("Skipped days: " + ", ".join(R["skipped"]))
if any(R["missing"].values()):
    st.warning("Some bars had no price for a leg and were filled from the nearest bar: "
               + ", ".join(f"leg {i + 1}: {n}" for i, n in R["missing"].items() if n))

m = st.columns(6)
m[0].metric("Net P&L", money(pnl[-1]))
m[1].metric("Best point", money(pnl.max()))
m[2].metric("Worst point", money(pnl.min()))
m[3].metric("Max drawdown", money(dd))
m[4].metric("Net credit" if net >= 0 else "Net debit", money(abs(net)))
m[5].metric("Bars / API calls", f"{len(g)} / {R['calls'] if cfgR['source'] == 'live' else 'n/a'}")
st.caption(f"{cfgR['symbol']} {g.iloc[0]['ts']:%d %b %H:%M} to {g.iloc[-1]['ts']:%d %b %H:%M}, expiry {R['expiry']:%d %b %Y}, "
           f"ATM at entry {R['atm_entry']}, source: {'Dhan' if cfgR['source'] == 'live' else 'simulated'}")

mode = st.radio("Chart", ["Combined P&L", "Leg prices", "Spot"], horizontal=True, label_visibility="collapsed")
st.plotly_chart(make_chart(R, mode), width="stretch")

tab1, tab2, tab3 = st.tabs(["Fills", "Daily", "Bar data"])
with tab1:
    F = fills_table(R)
    st.dataframe(F, width="stretch", hide_index=True)
    st.dataframe(leg_pnl_table(R), width="stretch", hide_index=True)
    st.download_button("Download fills as CSV", F.to_csv(index=False).encode(), "strategy_fills.csv", "text/csv")
with tab2:
    st.dataframe(daily_table(R), width="stretch", hide_index=True)
with tab3:
    B = bars_table(R)
    st.dataframe(B, width="stretch", hide_index=True, height=380)
    st.download_button("Download bar data as CSV", B.to_csv(index=False).encode(), "strategy_bars.csv", "text/csv")
