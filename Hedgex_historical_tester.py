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
    "NIFTY":     {"id": 13, "lot": 65, "step": 50,  "weekly": True,  "base": 25800, "seg": "NSE_FNO"},
    "BANKNIFTY": {"id": 25, "lot": 30, "step": 100, "weekly": False, "base": 58000, "seg": "NSE_FNO"},
    "FINNIFTY":  {"id": 27, "lot": 65, "step": 50,  "weekly": False, "base": 27500, "seg": "NSE_FNO"},
    "SENSEX":    {"id": 51, "lot": 20, "step": 100, "weekly": True,  "base": 85000, "seg": "BSE_FNO"},
}
# NSE moved index expiries from Thursday to Tuesday. Change here if you need
# a different switch date for older back tests.
EXPIRY_ERA_CUTOFF = date(2025, 9, 1)
SCAN_OFFSET = 25             # strikes scanned each side when searching for a target premium
UI_MAX_OFFSET = 100          # limit of the 'Steps from ATM' box only; a fixed strike has no limit
SIM_MAX_OFFSET = 10          # the simulated source mimics a narrower band, to exercise the fallback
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
    payload = {"exchangeSegment": cfg["seg"], "interval": interval, "securityId": cfg["id"],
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
def expiry_weekday(d: date, symbol: str = "NIFTY") -> int:
    """Weekday (Mon=0) on which `symbol` expires, as of date d. Change here for other eras."""
    if symbol == "SENSEX":          # BSE: Friday, then Tuesday, then Thursday
        if d >= date(2025, 9, 1):
            return 3
        return 1 if d >= date(2025, 1, 1) else 4
    return 1 if d >= EXPIRY_ERA_CUTOFF else 3   # NSE: Tuesday after the switch, else Thursday


def _last_weekday(y: int, m: int, wd: int) -> date:
    last = (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1))
    while last.weekday() != wd:
        last -= timedelta(days=1)
    return last


def expiry_list(flag: str, d: date, n: int = 6, symbol: str = "NIFTY") -> List[date]:
    """The next n expiries on or after d, as Dhan counts them (code 1 is the first)."""
    out: List[date] = []
    if flag == "WEEK":
        e = d
        while e.weekday() != expiry_weekday(e, symbol):
            e += timedelta(days=1)
        while len(out) < n:
            out.append(e)
            e += timedelta(days=7)
    else:
        y, m = d.year, d.month
        while len(out) < n:
            e = _last_weekday(y, m, expiry_weekday(date(y, m, 28), symbol))
            if e >= d:
                out.append(e)
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def code_for_day(flag: str, day: date, expiry: date, symbol: str = "NIFTY") -> Optional[int]:
    """Dhan expiryCode that points at `expiry` when queried for `day`."""
    lst = expiry_list(flag, day, n=8, symbol=symbol)
    for i, e in enumerate(lst):
        if abs((e - expiry).days) <= 3:    # tolerates holiday-shifted expiry dates
            return i + 1
    return None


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
    if abs(off) > SIM_MAX_OFFSET:
        return {}
    exp = expiry_list(flag, d, symbol=symbol)[code - 1]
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
        out["volume"].append(1000)
        out["oi"].append(int(40000 + 160000 * math.exp(-abs(off) / 5.0) * (1.3 if (opt == "CALL") == (off >= 0) else 0.8)))
        out["iv"].append(round(ivd * 100, 2)); out["strike"].append(K); out["spot"].append(spot)
    return {side: out}


# ============================================================================
# CACHED FETCH + PARSING
# ============================================================================
class _EmptyData(Exception):
    """Raised so that an empty Dhan answer is never cached (it may be a hiccup)."""


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=4000)
def _fetch_inner(source: str, symbol: str, day: str, strike: str, opt: str,
                 interval: str, flag: str, code: int, bucket: int) -> dict:
    fn = sim_rolling if source == "sim" else dhan_rolling
    out = fn(symbol, day, strike, opt, interval, flag, code)
    if not out:
        raise _EmptyData()
    return out


def fetch_cached(source: str, symbol: str, day: str, strike: str, opt: str,
                 interval: str, flag: str, code: int) -> dict:
    """Cached day of bars. Today's data is re-fetched every minute and yesterday's every hour, because a
    day that is still running (or just ended) grows; older days are cached for hours. Empty answers are not cached."""
    age = (now_ist().date() - date.fromisoformat(day)).days
    bucket = int(time.time() // 60) if age <= 0 else (int(time.time() // 3600) if age == 1 else 0)
    try:
        return _fetch_inner(source, symbol, day, strike, opt, interval, flag, code, bucket)
    except _EmptyData:
        return {}


def to_frame(data: dict, opt: str) -> pd.DataFrame:
    side = "ce" if opt == "CALL" else "pe"
    d = (data or {}).get(side) or {}
    ts = d.get("timestamp") or []
    cols = ["ts", "spot", "strike", "open", "close", "iv", "oi"]
    if not ts:
        return pd.DataFrame(columns=cols)
    n = len(ts)

    def arr(k):
        a = list(d.get(k) or [])
        return (a + [np.nan] * n)[:n]
    df = pd.DataFrame({
        "ts": pd.to_datetime(ts, unit="s", utc=True).tz_convert(IST).tz_localize(None),
        "spot": arr("spot"), "strike": arr("strike"), "open": arr("open"),
        "close": arr("close"), "iv": arr("iv"), "oi": arr("oi"),
    })
    return df.dropna(subset=["strike"]).assign(strike=lambda x: x["strike"].astype(int))


def strike_str(off: int) -> str:
    return "ATM" if off == 0 else f"ATM{off:+d}"


# ============================================================================
# LEG EXPIRY HELPERS
# ============================================================================
def expiry_options(symbol: str) -> List[str]:
    opts = ["Weekly 1", "Weekly 2", "Weekly 3"] if SYMBOLS[symbol]["weekly"] else []
    return opts + ["Monthly 1", "Monthly 2", "Monthly 3", "Custom date"]


def resolve_expiry(symbol: str, token: str, custom: Optional[date], entry: date) -> Tuple[str, date]:
    """(expiryFlag, expiry date) for a leg's expiry choice."""
    if token == "Custom date":
        return ("WEEK" if SYMBOLS[symbol]["weekly"] else "MONTH"), (custom or entry)
    kind, n = token.split()
    flag = "WEEK" if kind == "Weekly" else "MONTH"
    return flag, expiry_list(flag, entry, symbol=symbol)[int(n) - 1]


# ============================================================================
# REPLAY ENGINE
# ============================================================================
class ReplayError(Exception):
    pass


def _bs_est(opt: str, S: float, K: float, T: float, iv: float) -> float:
    sig = iv / 100 if iv > 1 else iv
    return max(0.05, _bs("CALL" if opt == "CALL" else "PUT", S, K, T, max(sig, 0.05)))


def run_replay(cfg: dict, specs: List[dict], log) -> dict:
    sym = cfg["symbol"]
    sc = SYMBOLS[sym]
    step, lot = sc["step"], int(cfg.get("lot") or sc["lot"])
    interval, src, fill = cfg["interval"], cfg["source"], cfg["fill"]
    entry_dt = datetime.combine(cfg["entry_date"], cfg["entry_time"])
    exit_dt = datetime.combine(cfg["exit_date"], cfg["exit_time"])
    if cfg.get("basket", True):
        if exit_dt <= entry_dt:
            raise ReplayError("Exit must be later than entry.")
        if cfg["entry_date"].weekday() >= 5 or cfg["exit_date"].weekday() >= 5:
            raise ReplayError("Entry and exit dates must be trading days.")
    if not specs:
        raise ReplayError("Switch on at least one leg (use the toggle at the top of each leg).")

    legs = []
    for i, s in enumerate(specs):
        tm = s.get("tm")
        if tm:
            l_in = datetime.combine(tm["ten_d"], tm["ten_t"])
            l_out = datetime.combine(tm["tex_d"], tm["tex_t"])
            if l_out <= l_in:
                raise ReplayError(f"Leg {i + 1}: its exit must be later than its entry.")
            if l_in.weekday() >= 5 or l_out.weekday() >= 5:
                raise ReplayError(f"Leg {i + 1}: its entry and exit dates must be trading days.")
        else:
            l_in, l_out = entry_dt, exit_dt
        flag, expiry = resolve_expiry(sym, s["exp"], s.get("cdate"), l_in.date())
        if expiry < l_in.date():
            raise ReplayError(f"Leg {i + 1}: expiry {expiry:%d %b %Y} is before the leg's entry date.")
        legs.append(dict(i=i, start_dt=l_in, exit_req=l_out, custom_tm=bool(tm), act=s["act"], type=s["type"], opt="CALL" if s["type"] == "CE" else "PUT",
                         mode=s["mode"], val=float(s["val"]), lots=int(s["lots"]), flag=flag, expiry=expiry,
                         lid=s.get("lid"), pxm=s.get("pxm", "Market"), pxv=float(s.get("pxv") or 0), pxe=s.get("pxe", "Market"),
                         pxx=float(s.get("pxx") or 0),
                         exp_close=datetime.combine(expiry, dtime(15, 30))))
    last_exp = max(L["exp_close"] for L in legs)
    last_out = max(L["exit_req"] for L in legs)
    capped = last_out > last_exp
    exit_eff = min(last_out, last_exp)
    calls0 = _net_store()["calls"]
    diag: List[dict] = []
    st.session_state["diag"] = diag

    # 1) ATM call bars per leg and day: spot, ATM strike per bar, time grid, IV
    first_day = min(L["start_dt"] for L in legs).date()
    days = [first_day + timedelta(days=k) for k in range((exit_eff.date() - first_day).days + 1)]
    days = [d for d in days if d.weekday() < 5]
    skipped = set()
    for L in legs:
        L["end_dt"] = min(L["exit_req"], L["exp_close"])
        L["expired"] = L["end_dt"] == L["exp_close"]
        L["frames"] = {}
        for d in days:
            if d > L["expiry"] or d < L["start_dt"].date() or d > L["end_dt"].date():
                continue
            code_d = code_for_day(L["flag"], d, L["expiry"], sym)
            if code_d is None:
                skipped.add(f"{d:%d %b} (expiry not found)")
                continue
            log(f"Leg {L['i'] + 1}: ATM bars for {d:%d %b}")
            df = to_frame(fetch_cached(src, sym, d.isoformat(), "ATM", "CALL", interval, L["flag"], code_d), "CALL")
            if df.empty:
                skipped.add(f"{d:%d %b} (no data, holiday?)")
                continue
            df = df[(df["ts"] >= L["start_dt"]) & (df["ts"] <= L["end_dt"])].reset_index(drop=True)
            if len(df):
                L["frames"][d] = (code_d, df)
        if L["start_dt"].date() not in L["frames"]:
            raise ReplayError(f"Leg {L['i'] + 1}: no bars on its entry date at or after its entry time. "
                              "Check the date, the time and the interval.")
    grid = (pd.concat([f[["ts", "spot"]] for L in legs for _, f in L["frames"].values()])
            .sort_values("ts").drop_duplicates("ts").reset_index(drop=True))
    if len(grid) < 2:
        raise ReplayError("Fewer than two bars between entry and exit. Widen the window.")

    # 2) resolve each leg to an absolute strike at its own entry bar
    for L in legs:
        sd = L["start_dt"].date()
        code0, f0 = L["frames"][sd]
        row = f0.iloc[0]
        t_leg = row["ts"]
        L["start_ts"] = t_leg
        atm = int(row["strike"])
        up = to_frame(fetch_cached(src, sym, sd.isoformat(), "ATM+1", "CALL", interval,
                                   L["flag"], code0), "CALL")
        up = up[up["ts"] == t_leg]
        if len(up) and int(up.iloc[0]["strike"]) > atm:
            step = int(up.iloc[0]["strike"]) - atm      # real strike gap reported by Dhan
        L["atm_entry"] = atm
        if L["mode"] == "ATM offset":
            off = int(round(L["val"]))
            L["K"], L["sel"] = atm + off * step, strike_str(off)
        elif L["mode"] == "Fixed strike":
            L["K"] = int(round(L["val"] / step)) * step
            L["sel"] = "fixed"
        else:
            log(f"Leg {L['i'] + 1}: scanning strikes for a premium near {L['val']:g}")
            best = None
            for off in range(-SCAN_OFFSET, SCAN_OFFSET + 1):
                f = to_frame(fetch_cached(src, sym, sd.isoformat(), strike_str(off), L["opt"],
                                          interval, L["flag"], code0), L["opt"])
                f = f[f["ts"] == t_leg]
                if len(f):
                    p = float(f.iloc[0][fill])
                    if best is None or abs(p - L["val"]) < abs(best[1] - L["val"]):
                        best = (int(f.iloc[0]["strike"]), p)
            if best is None:
                raise ReplayError(f"Leg {L['i'] + 1}: no strike returned prices at the entry bar.")
            L["K"], L["sel"] = best[0], f"~{L['val']:g}"

    # 3) price series per leg
    ts_arr = grid["ts"]
    for L in legs:
        parts = []
        for d, (code_d, atm_df) in L["frames"].items():
            offs = sorted(set(((L["K"] - atm_df["strike"]) / step).round().astype(int)), key=abs)
            dead = {1: None, -1: None}     # nearest offset Dhan returned nothing for, per side
            tried = set()
            for off in offs:
                sg = 1 if off > 0 else -1
                if off != 0 and dead[sg] is not None and abs(off) >= dead[sg]:
                    continue
                log(f"Leg {L['i'] + 1} {L['K']} {L['type']}: {d:%d %b} {strike_str(off)}")
                tried.add(off)
                f = to_frame(fetch_cached(src, sym, d.isoformat(), strike_str(off), L["opt"],
                                          interval, L["flag"], code_d), L["opt"])
                if f.empty:
                    diag.append(dict(leg=L["i"] + 1, day=f"{d:%d %b}", flag=f"{L['flag']} {code_d}", offset=strike_str(off),
                                     rows=0, held_strike_rows=0))
                    if off != 0:
                        dead[sg] = abs(off)      # farther strikes on this side will be empty too
                    continue
                n_all = len(f)
                f = f[f["strike"] == L["K"]]
                diag.append(dict(leg=L["i"] + 1, day=f"{d:%d %b}", flag=f"{L['flag']} {code_d}", offset=strike_str(off),
                                 rows=n_all, held_strike_rows=len(f)))
                if len(f):
                    parts.append(f[["ts", "open", "close"]])
            # rescue: bars still without the held strike. The rolling ATM can differ by one step between the
            # ATM call series and the series we read, so look at the neighbouring offsets for those bars only.
            have = set(pd.concat(parts)["ts"]) if parts else set()
            gap = atm_df[(atm_df["ts"] <= L["end_dt"]) & (~atm_df["ts"].isin(have))]
            if len(gap):
                want = set()
                for stk in gap["strike"]:
                    o = int(round((L["K"] - stk) / step))
                    want |= {o - 2, o - 1, o + 1, o + 2}
                for off in sorted(want - tried, key=abs):
                    log(f"Leg {L['i'] + 1} {L['K']} {L['type']}: {d:%d %b} {strike_str(off)} (filling gaps)")
                    f = to_frame(fetch_cached(src, sym, d.isoformat(), strike_str(off), L["opt"],
                                              interval, L["flag"], code_d), L["opt"])
                    n_all = len(f)
                    f = f[(f["strike"] == L["K"]) & (f["ts"].isin(set(gap["ts"])))]
                    diag.append(dict(leg=L["i"] + 1, day=f"{d:%d %b}", flag=f"{L['flag']} {code_d} (gap fill)",
                                     offset=strike_str(off), rows=n_all, held_strike_rows=len(f)))
                    if len(f):
                        parts.append(f[["ts", "open", "close"]])
            # second rescue: the last weekly expiry of a month is also the monthly expiry, and Dhan may serve
            # that contract under the other expiry flag. Try it for the bars that are still missing.
            have = set(pd.concat(parts)["ts"]) if parts else set()
            gap = atm_df[(atm_df["ts"] <= L["end_dt"]) & (~atm_df["ts"].isin(have))]
            alt = "MONTH" if L["flag"] == "WEEK" else "WEEK"
            if len(gap) and (alt == "MONTH" or SYMBOLS[sym]["weekly"]):
                lst = expiry_list(alt, d, 8, sym)
                if L["expiry"] in lst:                       # exact same expiry date, never a neighbouring contract
                    alt_code = lst.index(L["expiry"]) + 1
                    want = set()
                    for stk in gap["strike"]:
                        o = int(round((L["K"] - stk) / step))
                        want |= {o - 1, o, o + 1}
                    gts = set(gap["ts"])
                    for off in sorted(want, key=abs):
                        log(f"Leg {L['i'] + 1} {L['K']} {L['type']}: {d:%d %b} {strike_str(off)} ({alt.lower()} series)")
                        f = to_frame(fetch_cached(src, sym, d.isoformat(), strike_str(off), L["opt"],
                                                  interval, alt, alt_code), L["opt"])
                        n_all = len(f)
                        f = f[(f["strike"] == L["K"]) & (f["ts"].isin(gts))]
                        diag.append(dict(leg=L["i"] + 1, day=f"{d:%d %b}", flag=f"{alt} {alt_code} (other series)",
                                         offset=strike_str(off), rows=n_all, held_strike_rows=len(f)))
                        if len(f):
                            parts.append(f[["ts", "open", "close"]])
        data = (pd.concat(parts).drop_duplicates("ts").set_index("ts") if parts
                else pd.DataFrame(columns=["open", "close"], dtype=float))
        p = np.array(data[fill].reindex(ts_arr), dtype=float) if len(data) else np.full(len(grid), np.nan)
        pc = np.array(data["close"].reindex(ts_arr), dtype=float) if len(data) else np.full(len(grid), np.nan)
        iv_all = pd.concat([f["ts"].to_frame().assign(iv=f["iv"]) for _, f in L["frames"].values()]) \
            .drop_duplicates("ts").set_index("ts")["iv"].reindex(ts_arr).ffill().bfill().to_numpy(dtype=float, copy=True)
        valid = ((ts_arr >= L["start_ts"]) & (ts_arr <= L["end_dt"])).to_numpy()
        idx_v = np.where(valid)[0]
        if not len(idx_v):
            raise ReplayError(f"Leg {L['i'] + 1}: no bars between its entry and exit.")
        start_idx, end_idx = int(idx_v[0]), int(idx_v[-1])
        miss = np.isnan(p) & valid
        miss_ts = [t for t in ts_arr[miss]]
        est = np.zeros(len(grid), dtype=bool)
        L["missing"] = int(miss.sum())
        if miss.any():
            if cfg["estimate"] == "Estimate":
                for j in np.where(miss)[0]:
                    T = max(0.0, (L["exp_close"] - ts_arr.iloc[j]).total_seconds() / (365 * 86400))
                    if np.isfinite(iv_all[j]):
                        p[j] = _bs_est(L["opt"], float(grid.iloc[j]["spot"]), L["K"], T, float(iv_all[j]))
                        est[j] = True
            else:
                p[miss] = np.nan     # Real only: hold the last real traded price on bars with no row
        if L["expired"] and end_idx >= 0 and np.isfinite(pc[end_idx]):
            p[end_idx], est[end_idx] = pc[end_idx], False   # settlement uses the last bar close
        p[~valid] = np.nan
        p = pd.Series(p).ffill().bfill().to_numpy(copy=True)
        if not np.isfinite(p).all():
            raise ReplayError(
                f"Dhan returned no price at all for leg {L['i'] + 1} ({L['K']} {L['type']} {L['expiry']:%d %b}) on the selected "
                "dates. Dhan's rolling data only serves strikes within a band around ATM, and how wide that band is depends on "
                "the expiry and the day, so this strike is not available for these dates. At your entry bar the ATM strike "
                f"was {L['atm_entry']}, so check that the strike you entered is near the index level on those dates. "
                "Open 'Data diagnostics' to see what was requested.")
        held = miss & ~est
        L["held_n"] = int(held.sum())
        L["held_ts"] = [f"{t:%d %b %H:%M}" for t in ts_arr[held]][:6]
        L["man_entry"] = L["man_exit"] = False
        L["auto_in"], L["auto_out"] = float(p[start_idx]), float(p[end_idx])
        if L["pxm"] == "Manual":
            if L["pxv"] <= 0:
                raise ReplayError(f"Leg {L['i'] + 1}: enter a manual entry price above zero.")
            p[:start_idx + 1], est[:start_idx + 1], L["man_entry"] = L["pxv"], False, True
        if L["pxe"] == "Manual":
            if L["pxx"] <= 0:
                raise ReplayError(f"Leg {L['i'] + 1}: enter a manual exit price above zero.")
            p[end_idx:], est[end_idx], L["man_exit"] = L["pxx"], False, True
        L.update(iv_atm=iv_all, prices=p, est=est, end_idx=end_idx, start_idx=start_idx, qty=L["lots"] * lot, sign=1 if L["act"] == "BUY" else -1,
                 name=f"{sym} {L['K']} {L['type']} {L['expiry']:%d %b}", frames=None)

    pnl = np.zeros(len(grid))
    for L in legs:
        pnl += L["sign"] * (L["prices"] - L["prices"][0]) * L["qty"]
    R = {"cfg": cfg, "grid": grid, "legs": legs, "pnl": pnl, "capped": capped, "skipped": sorted(skipped),
         "est_total": int(np.any([L["est"] for L in legs], axis=0).sum())}
    R["greeks_net"] = attach_greeks(legs, grid)
    R["gex"], R["gex_err"] = None, None
    if cfg.get("gex"):
        try:
            R["gex"] = compute_gex(cfg, R, lot, log)
        except Exception as e:                       # the replay itself is still valid
            R["gex_err"] = str(e)
    R["calls"] = (_net_store()["calls"] - calls0) if src == "live" else None
    return R


# ============================================================================
# GREEKS OVER THE HOLD AND GEX SUMMARY
# ============================================================================
try:
    from scipy.special import erf as _erf_arr
except Exception:                                    # scipy is optional
    _erf_arr = np.vectorize(math.erf)

GEX_N = 10             # strikes read on each side of ATM for the GEX snapshot
GEX_SCALE = 1e9        # same scaling as the HedGEX dashboard for index options
GEX_R = 0.07


def _ncdf_a(x):
    return 0.5 * (1.0 + _erf_arr(np.asarray(x, dtype=float) / math.sqrt(2.0)))


def _bs_arr(is_call: bool, S, K, T, sig, r: float = GEX_R):
    S, T, sig = (np.asarray(a, dtype=float) for a in (S, T, sig))
    live = (T > 1e-7) & (sig > 0)
    intr = np.maximum(S - K, 0.0) if is_call else np.maximum(K - S, 0.0)
    Ts, sg = np.where(live, T, 1.0), np.where(live, sig, 0.2)
    sq = sg * np.sqrt(Ts)
    d1 = (np.log(S / K) + (r + sg * sg / 2.0) * Ts) / sq
    d2 = d1 - sq
    if is_call:
        v = S * _ncdf_a(d1) - K * np.exp(-r * Ts) * _ncdf_a(d2)
    else:
        v = K * np.exp(-r * Ts) * _ncdf_a(-d2) - S * _ncdf_a(-d1)
    return np.where(live, v, intr)


def implied_vol_arr(is_call: bool, S, K, T, price) -> np.ndarray:
    """Implied vol per bar by bisection. NaN where the price is below intrinsic or time is up."""
    S, T, price = (np.asarray(a, dtype=float) for a in (S, T, price))
    lo, hi = np.full(len(S), 0.01), np.full(len(S), 3.0)
    for _ in range(45):
        mid = (lo + hi) / 2.0
        up = _bs_arr(is_call, S, K, T, mid) > price
        hi, lo = np.where(up, mid, hi), np.where(up, lo, mid)
    iv = (lo + hi) / 2.0
    intr = np.maximum(S - K, 0.0) if is_call else np.maximum(K - S, 0.0)
    bad = (T <= 1e-7) | (price <= intr + 1e-6) | (iv >= 2.99) | (iv <= 0.0101)
    iv[bad] = np.nan
    return iv


def greeks_arr(is_call: bool, S, K, T, sig, r: float = GEX_R) -> dict:
    S, T, sig = (np.asarray(a, dtype=float) for a in (S, T, sig))
    live = (T > 1e-7) & (sig > 0)
    Ts, sg = np.where(live, T, 1.0), np.where(live, sig, 0.2)
    sq = sg * np.sqrt(Ts)
    d1 = (np.log(S / K) + (r + sg * sg / 2.0) * Ts) / sq
    d2 = d1 - sq
    pdf = np.exp(-d1 * d1 / 2.0) / math.sqrt(2.0 * math.pi)
    if is_call:
        delta = _ncdf_a(d1)
        theta = -S * pdf * sg / (2.0 * np.sqrt(Ts)) - r * K * np.exp(-r * Ts) * _ncdf_a(d2)
        itm = (S > K).astype(float)
    else:
        delta = _ncdf_a(d1) - 1.0
        theta = -S * pdf * sg / (2.0 * np.sqrt(Ts)) + r * K * np.exp(-r * Ts) * _ncdf_a(-d2)
        itm = -(S < K).astype(float)
    return dict(delta=np.where(live, delta, itm), gamma=np.where(live, pdf / (S * sq), 0.0),
                theta=np.where(live, theta / 365.0, 0.0), vega=np.where(live, S * pdf * np.sqrt(Ts) / 100.0, 0.0))


def attach_greeks(legs: List[dict], grid: pd.DataFrame) -> dict:
    """Position Greeks per bar for every leg and for the whole strategy. A leg counts only between its entry and exit."""
    S = grid["spot"].to_numpy(dtype=float)
    n = len(grid)
    idx = np.arange(n)
    net = {k: np.zeros(n) for k in ("delta", "gamma", "theta", "vega")}
    for L in legs:
        is_call = L["type"] == "CE"
        T = np.maximum((L["exp_close"] - grid["ts"]).dt.total_seconds().to_numpy() / (365 * 86400), 0.0)
        iv = implied_vol_arr(is_call, S, L["K"], T, L["prices"])
        iv = pd.Series(iv).ffill().bfill().to_numpy(dtype=float, copy=True)
        if not np.isfinite(iv).all():                       # no usable price at all: fall back to ATM IV
            fb = np.array(L.get("iv_atm", np.full(n, 15.0)), dtype=float)
            fb = np.where(fb > 1, fb / 100.0, fb)
            iv = np.where(np.isfinite(iv), iv, fb)
        g = greeks_arr(is_call, S, L["K"], T, iv)
        on = (idx >= L["start_idx"]) & (idx <= L["end_idx"])
        mult = L["sign"] * L["qty"] * on
        L["iv_leg"] = np.where(on, iv * 100.0, np.nan)
        L["g"] = {k: v * mult for k, v in g.items()}
        for k in net:
            net[k] += L["g"][k]
    return net


def gex_snapshot(src: str, sym: str, day: date, t, flag: str, code: int, interval: str, lot: int,
                 expiry: date, log) -> Optional[pd.DataFrame]:
    """GEX by strike at bar t, from OI and IV of ATM-N .. ATM+N rolling strikes (HedGEX formula)."""
    rows = []
    for o in range(-GEX_N, GEX_N + 1):
        log(f"GEX snapshot {day:%d %b} {t:%H:%M}: {strike_str(o)}")
        fc = to_frame(fetch_cached(src, sym, day.isoformat(), strike_str(o), "CALL", interval, flag, code), "CALL")
        fp = to_frame(fetch_cached(src, sym, day.isoformat(), strike_str(o), "PUT", interval, flag, code), "PUT")
        c, p = fc[fc["ts"] == t], fp[fp["ts"] == t]
        if c.empty or p.empty:
            continue
        c, p = c.iloc[0], p.iloc[0]
        if int(c["strike"]) != int(p["strike"]):
            continue
        rows.append(dict(strike=int(c["strike"]), spot=float(c["spot"]), call_oi=float(c["oi"] or 0), put_oi=float(p["oi"] or 0),
                         call_iv=float(c["iv"] or 0), put_iv=float(p["iv"] or 0)))
    if len(rows) < 3:
        return None
    df = pd.DataFrame(rows).sort_values("strike").reset_index(drop=True)
    S = float(df["spot"].median())
    T = max(0.0, (datetime.combine(expiry, dtime(15, 30)) - t).total_seconds()) / (365 * 86400)
    nv = lambda v: v / 100.0 if v > 1 else v
    cg = np.array([float(greeks_arr(True, [S], k, [T], [max(nv(v), 0.05)])["gamma"][0]) if T > 0 else 0.0
                   for k, v in zip(df["strike"], df["call_iv"])])
    pg = np.array([float(greeks_arr(False, [S], k, [T], [max(nv(v), 0.05)])["gamma"][0]) if T > 0 else 0.0
                   for k, v in zip(df["strike"], df["put_iv"])])
    df["call_gex"] = df["call_oi"] * cg * S ** 2 * lot / GEX_SCALE
    df["put_gex"] = -(df["put_oi"] * pg * S ** 2 * lot / GEX_SCALE)
    df["net_gex"] = df["call_gex"] + df["put_gex"]
    df.attrs.update(spot=S, ts=t, expiry=expiry, day=day)
    return df


def gex_summary(df: pd.DataFrame) -> dict:
    S = df.attrs["spot"]
    d = df.sort_values("strike")
    flips = []
    for a, b in zip(d.itertuples(), list(d.itertuples())[1:]):
        if a.net_gex == 0 or a.net_gex * b.net_gex < 0:
            w = abs(a.net_gex) / (abs(a.net_gex) + abs(b.net_gex)) if (abs(a.net_gex) + abs(b.net_gex)) else 0.5
            flips.append(a.strike + (b.strike - a.strike) * w)
    flip = min(flips, key=lambda x: abs(x - S)) if flips else None
    net = float(d["net_gex"].sum())
    return dict(spot=S, net=net, call=float(d["call_gex"].sum()), put=float(d["put_gex"].sum()),
                regime="Positive gamma (dealers dampen moves)" if net > 0 else "Negative gamma (dealers amplify moves)",
                flip=flip, call_wall=int(d.loc[d["call_gex"].idxmax(), "strike"]), put_wall=int(d.loc[d["put_gex"].idxmin(), "strike"]),
                strikes=f"{int(d['strike'].min())} to {int(d['strike'].max())}")


def compute_gex(cfg: dict, R: dict, lot: int, log) -> dict:
    src, sym, interval = cfg["source"], cfg["symbol"], cfg["interval"]
    grid, legs = R["grid"], R["legs"]
    out = {}
    for name, t in (("Entry", grid.iloc[0]["ts"]), ("Exit", grid.iloc[-1]["ts"])):
        day = t.date()
        cands = sorted([L for L in legs if L["expiry"] >= day], key=lambda L: L["expiry"])
        if not cands:
            continue
        L = cands[0]
        code = code_for_day(L["flag"], day, L["expiry"], sym)
        if code is None:
            continue
        df = gex_snapshot(src, sym, day, t, L["flag"], code, interval, lot, L["expiry"], log)
        if df is not None:
            out[name] = df
    if not out:
        raise RuntimeError("Dhan returned too few strikes with open interest at the entry and exit bars.")
    return out


# ============================================================================
# FORMAT HELPERS
# ============================================================================
def money(v: float, sign: bool = False) -> str:
    n = f"{int(round(abs(v)))}"
    if len(n) > 3:
        head, tail, parts = n[:-3], n[-3:], []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        n = ",".join(parts + [tail])
    pre = "-" if v < 0 else ("+" if sign and v > 0 else "")
    return f"{pre}₹{n}"


def cls(v: float) -> str:
    return "pos" if v > 0 else ("neg" if v < 0 else "flat")


def fmt_ts(t) -> str:
    return f"{t:%d %b %H:%M}"


def esc(s) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def html_table(headers: List[str], rows: List[List[str]], align: Optional[List[str]] = None) -> str:
    align = align or ["l"] * len(headers)
    th = "".join(f'<th class="{a}">{h}</th>' for h, a in zip(headers, align))
    body = "".join("<tr>" + "".join(f'<td class="{a}">{c}</td>' for c, a in zip(r, align)) + "</tr>" for r in rows)
    return f'<div class="hx-tablewrap"><table class="hx-table"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def badge(act: str) -> str:
    return f'<span class="hx-badge {act.lower()}">{act}</span>'


def sparkline(vals, w=240, h=56) -> str:
    v = np.asarray(vals, dtype=float)
    if len(v) > 140:
        v = v[np.linspace(0, len(v) - 1, 140).astype(int)]
    lo, hi = min(v.min(), 0), max(v.max(), 0)
    rng = (hi - lo) or 1.0
    xs = np.linspace(2, w - 2, len(v))
    ys = h - 4 - (v - lo) / rng * (h - 8)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    zero = h - 4 - (0 - lo) / rng * (h - 8)
    col = "var(--hx-pos)" if v[-1] >= 0 else "var(--hx-neg)"
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" preserveAspectRatio="none" aria-hidden="true">'
            f'<line x1="0" x2="{w}" y1="{zero:.1f}" y2="{zero:.1f}" stroke="var(--hx-line)" stroke-dasharray="3 3"/>'
            f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round"/></svg>')


# ============================================================================
# RESULT BLOCKS
# ============================================================================
def render_header(R: dict):
    c, g = R["cfg"], R["grid"]
    chips = [f'<span class="hx-chip strong">{c["symbol"]}</span>',
             f'<span class="hx-chip">{fmt_ts(g.iloc[0]["ts"])} → {fmt_ts(g.iloc[-1]["ts"])}</span>',
             f'<span class="hx-chip">{c["interval"]} min bars</span>',
             f'<span class="hx-chip">Fill: {c["fill"]}</span>',
             f'<span class="hx-chip {"live" if c["source"] == "live" else "sim"}">'
             f'{"P&L from Dhan data" if c["source"] == "live" else "Simulated data"}</span>']
    st.markdown(f'<div class="hx-chips">{"".join(chips)}</div>', unsafe_allow_html=True)


def render_hero(R: dict):
    pnl = R["pnl"]
    g = R["grid"]
    net = sum(-L["sign"] * L["prices"][0] * L["qty"] for L in R["legs"])
    calls = "n/a" if R["calls"] is None else str(R["calls"])
    kpis = [("Best point", money(pnl.max(), True), cls(pnl.max()), "Highest P&L during the hold"),
            ("Net credit" if net >= 0 else "Net debit", money(abs(net)), "", "Premium at entry, all legs"),
            ("Bars", str(len(g)), "", f"{g['ts'].dt.date.nunique()} trading day(s)"),
            ("API calls", calls, "", "Cached bars are free")]
    cards = "".join(f'<div class="hx-kpi"><div class="k">{k}</div><div class="v {c}">{v}</div><div class="s">{s}</div></div>'
                    for k, v, c, s in kpis)
    final = pnl[-1]
    st.markdown(
        f'<div class="hx-hero"><div class="hx-main {cls(final)}">'
        f'<div class="k">Net P&amp;L</div><div class="big {cls(final)}">{money(final, True)}</div>'
        f'<div class="spark">{sparkline(pnl)}</div></div>'
        f'<div class="hx-kpis">{cards}</div></div>', unsafe_allow_html=True)


def render_legs(R: dict):
    out = []
    mx = max(abs(L["sign"] * (L["prices"][-1] - L["prices"][0]) * L["qty"]) for L in R["legs"]) or 1.0
    for L in R["legs"]:
        pl = L["sign"] * (L["prices"][-1] - L["prices"][0]) * L["qty"]
        w = abs(pl) / mx * 100
        tag = '<span class="hx-mini warn">expired</span>' if L["expired"] else ""
        tag += (f'<span class="hx-mini">{L["start_ts"]:%d %b %H:%M} to {L["exit_req"]:%d %b %H:%M}</span>'
                if L.get("custom_tm") else "")
        tag += '<span class="hx-mini warn">manual entry</span>' if L.get("man_entry") else ""
        tag += '<span class="hx-mini warn">manual exit</span>' if L.get("man_exit") else ""
        est = f'<span class="hx-mini">{int(L["est"].sum())} est.</span>' if L["est"].any() else ""
        out.append(
            f'<div class="hx-leg {L["act"].lower()}"><div class="top">{badge(L["act"])}'
            f'<span class="nm">{esc(L["name"])}</span>{tag}{est}</div>'
            f'<div class="px"><span>{L["prices"][0]:,.2f}</span><span class="arr">→</span><span>{L["prices"][-1]:,.2f}</span>'
            f'<span class="qty">{L["lots"]} lot · {L["qty"]} qty · {esc(L["sel"])}</span></div>'
            f'<div class="pl {cls(pl)}">{money(pl, True)}</div>'
            f'<div class="bar"><i class="{cls(pl)}" style="width:{w:.0f}%"></i></div></div>')
    st.markdown(f'<div class="hx-legs">{"".join(out)}</div>', unsafe_allow_html=True)


def make_chart(R: dict, mode: str) -> go.Figure:
    g = R["grid"]
    x = g["ts"]
    pnl = R["pnl"]
    fig = go.Figure()
    if mode == "Combined P&L":
        fig.add_trace(go.Scatter(x=x, y=np.where(pnl >= 0, pnl, 0), mode="none", fill="tozeroy",
                                 fillcolor="rgba(22,163,122,0.18)", hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=np.where(pnl < 0, pnl, 0), mode="none", fill="tozeroy",
                                 fillcolor="rgba(229,72,77,0.18)", hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=pnl, mode="lines", name="P&L", line=dict(color="#5aa2ff", width=2.2),
                                 hovertemplate="₹%{y:,.0f}<extra>P&L</extra>"))
        fig.add_hline(y=0, line_color="rgba(148,163,184,0.6)", line_width=1)
        i_hi, i_lo = int(np.argmax(pnl)), int(np.argmin(pnl))
        fig.add_trace(go.Scatter(x=[x.iloc[i_hi], x.iloc[i_lo]], y=[pnl[i_hi], pnl[i_lo]], mode="markers+text",
                                 text=[f"High {money(pnl[i_hi], True)}", f"Low {money(pnl[i_lo], True)}"], textposition=["top center", "bottom center"],
                                 marker=dict(size=8, color=["#16a37a", "#e5484d"]), showlegend=False, hoverinfo="skip"))
        ey = [pnl[0], pnl[-1]]
    elif mode == "Drawdown":
        dd = pnl - np.maximum.accumulate(pnl)
        fig.add_trace(go.Scatter(x=x, y=dd, mode="lines", fill="tozeroy", name="Drawdown",
                                 line=dict(color="#e5484d", width=1.8), fillcolor="rgba(229,72,77,0.18)",
                                 hovertemplate="₹%{y:,.0f}<extra>Drawdown</extra>"))
        ey = [dd[0], dd[-1]]
    elif mode == "Leg prices":
        pal = ["#5aa2ff", "#f2b84b", "#a78bfa", "#2dd4bf", "#f472b6", "#a3e635", "#fb923c", "#94a3b8"]
        for L in R["legs"]:
            fig.add_trace(go.Scatter(x=x, y=np.where(np.arange(len(x)) >= L["start_idx"], L["prices"], np.nan), mode="lines",
                                     name=f"{L['act'].lower()} {L['K']} {L['type']}",
                                     line=dict(color=pal[L["i"] % 8], width=2),
                                     hovertemplate="₹%{y:,.2f}<extra>" + f"{L['K']} {L['type']}" + "</extra>"))
        ey = [R["legs"][0]["prices"][0], R["legs"][0]["prices"][-1]]
    else:
        fig.add_trace(go.Scatter(x=x, y=g["spot"], mode="lines", name=R["cfg"]["symbol"],
                                 line=dict(color="#5aa2ff", width=2.2), hovertemplate="%{y:,.2f}<extra>Spot</extra>"))
        for L in R["legs"]:
            fig.add_hline(y=L["K"], line_dash="dot", line_color="rgba(148,163,184,0.55)",
                          annotation_text=f"{L['K']} {L['type']}", annotation_position="right")
        ey = [g["spot"].iloc[0], g["spot"].iloc[-1]]

    fig.add_trace(go.Scatter(x=[x.iloc[0], x.iloc[-1]], y=ey, mode="markers+text", text=["Entry", "Exit"],
                             textposition=["top right", "top left"], showlegend=False, hoverinfo="skip",
                             marker=dict(size=11, color="#f2b84b", line=dict(color="#0b1118", width=2))))
    # estimated stretches and day separators
    est_any = np.any([L["est"] for L in R["legs"]], axis=0)
    if est_any.any() and mode != "Spot":
        idx = np.where(est_any)[0]
        for grp in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            fig.add_shape(type="rect", xref="x", yref="paper", x0=x.iloc[grp[0]], x1=x.iloc[grp[-1]], y0=0, y1=1,
                          fillcolor="rgba(242,184,75,0.10)", line_width=0, layer="below")
    days = g["ts"].dt.date
    for i in range(1, len(g)):
        if days.iloc[i] != days.iloc[i - 1]:
            fig.add_shape(type="line", xref="x", yref="paper", x0=x.iloc[i], x1=x.iloc[i], y0=0, y1=1,
                          line=dict(color="rgba(148,163,184,0.5)", width=1, dash="dot"))
    present = set(days)
    d0, d1 = min(present), max(present)
    gaps = [(d0 + timedelta(days=k)).isoformat() for k in range((d1 - d0).days + 1)
            if (d0 + timedelta(days=k)) not in present and (d0 + timedelta(days=k)).weekday() < 5]
    breaks = [dict(bounds=["sat", "mon"]), dict(bounds=[15.5, 9.25], pattern="hour")]
    if gaps:
        breaks.append(dict(values=gaps))
    fig.update_xaxes(rangebreaks=breaks, showgrid=False, tickformat="%d %b\n%H:%M", showspikes=True,
                     spikemode="across", spikethickness=1, spikecolor="rgba(148,163,184,0.6)", spikedash="dot")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.15)", zeroline=False,
                     tickprefix="₹" if mode in ("Combined P&L", "Drawdown", "Leg prices") else "")
    fig.update_layout(height=400, margin=dict(l=8, r=8, t=24, b=8), hovermode="x unified",
                      legend=dict(orientation="h", y=1.1, x=0), font=dict(family="IBM Plex Sans, sans-serif", size=12))
    return fig


def payoff_figure(R: dict):
    exps = {L["expiry"] for L in R["legs"]}
    if len(exps) > 1:
        return None, None
    s0 = float(R["grid"]["spot"].iloc[0])
    s1 = float(R["grid"]["spot"].iloc[-1])
    xs = np.linspace(s0 * 0.93, s0 * 1.07, 561)
    tot = np.zeros_like(xs)
    for L in R["legs"]:
        intr = np.maximum(xs - L["K"], 0) if L["type"] == "CE" else np.maximum(L["K"] - xs, 0)
        tot += L["sign"] * (intr - L["prices"][0]) * L["qty"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=np.where(tot >= 0, tot, 0), mode="none", fill="tozeroy",
                             fillcolor="rgba(22,163,122,0.2)", hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=xs, y=np.where(tot < 0, tot, 0), mode="none", fill="tozeroy",
                             fillcolor="rgba(229,72,77,0.2)", hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=xs, y=tot, mode="lines", line=dict(color="#5aa2ff", width=2.2),
                             hovertemplate="Spot %{x:,.0f}<br>₹%{y:,.0f}<extra>At expiry</extra>", showlegend=False))
    fig.add_hline(y=0, line_color="rgba(148,163,184,0.6)", line_width=1)
    for v, lab in ((s0, "Entry spot"), (s1, "Exit spot")):
        fig.add_vline(x=v, line_dash="dot", line_color="#f2b84b", annotation_text=lab, annotation_position="top")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.15)", zeroline=False, tickprefix="₹")
    fig.update_layout(height=380, margin=dict(l=8, r=8, t=24, b=8), font=dict(family="IBM Plex Sans, sans-serif", size=12))
    sgn = np.sign(tot)
    be = [float(xs[i] - tot[i] * (xs[i + 1] - xs[i]) / (tot[i + 1] - tot[i]))
          for i in range(len(xs) - 1) if sgn[i] != sgn[i + 1] and tot[i + 1] != tot[i]]
    return fig, {"max": float(tot.max()), "min": float(tot.min()), "be": be, "edge": (float(tot[0]), float(tot[-1]))}


def fills_rows(R: dict):
    g = R["grid"]
    rows = []
    for L in R["legs"]:
        t0 = g.iloc[L["start_idx"]]["ts"]
        t1 = g.iloc[L["end_idx"]]["ts"]
        rows.append((t0, 0, L, "Entry", L["act"], L["prices"][L["start_idx"]], bool(L["est"][L["start_idx"]])))
        rows.append((t1, 1, L, "Expiry" if L["expired"] else "Exit", "SELL" if L["act"] == "BUY" else "BUY",
                     L["prices"][L["end_idx"]], bool(L["est"][L["end_idx"]])))
    rows.sort(key=lambda r: (r[0], r[1], r[2]["i"]))
    return rows


def fills_dataframe(R: dict) -> pd.DataFrame:
    return pd.DataFrame([{"Date": f"{t:%Y-%m-%d}", "Time": f"{t:%H:%M}", "Event": ev, "Action": act,
                          "Instrument": L["name"], "Selection": L["sel"], "Qty": L["qty"], "Price": round(px, 2),
                          "Estimated": est} for t, _, L, ev, act, px, est in fills_rows(R)])


def render_fills(R: dict):
    rows = []
    for t, _, L, ev, act, px, est in fills_rows(R):
        rows.append([f"{t:%d %b %Y}", f"{t:%H:%M}", f'<span class="hx-ev {ev.lower()}">{ev}</span>', badge(act),
                     esc(L["name"]), esc(L["sel"]), f"{L['qty']:,}", f"{px:,.2f}{'*' if est else ''}{'†' if ((ev == 'Entry' and L.get('man_entry')) or (ev != 'Entry' and L.get('man_exit'))) else ''}",
                     money(px * L["qty"])])
    st.markdown(html_table(["Date", "Time", "Event", "Action", "Instrument", "Selection", "Qty", "Price", "Value"], rows,
                           ["l", "l", "l", "l", "l", "l", "r", "r", "r"]), unsafe_allow_html=True)
    if any(L.get("man_entry") or L.get("man_exit") for L in R["legs"]):
        st.caption("† Price typed in manually, not taken from Dhan.")
    if any(r[6] for r in fills_rows(R)):
        st.caption("* Price estimated with Black-Scholes because Dhan does not serve that strike on this bar.")
    lr = []
    for L in R["legs"]:
        pl = L["sign"] * (L["prices"][L["end_idx"]] - L["prices"][0]) * L["qty"]
        lr.append([badge(L["act"]), esc(L["name"]), f"{L['lots']}", f"{L['prices'][0]:,.2f}",
                   f"{L['prices'][L['end_idx']]:,.2f}", f'<span class="{cls(pl)}">{money(pl, True)}</span>'])
    st.markdown("<div style='height:10px'></div>" + html_table(
        ["Leg", "Instrument", "Lots", "Entry", "Exit", "P&L"], lr, ["l", "l", "r", "r", "r", "r"]), unsafe_allow_html=True)


GREEK_META = {"delta": ("Delta", "Share-equivalent exposure (units of the underlying)"),
              "gamma": ("Gamma", "Change in delta for a 1 point move"),
              "theta": ("Theta per day", "Rupees gained or lost per day from time decay"),
              "vega": ("Vega per vol point", "Rupees gained or lost per 1 point change in IV")}
LEG_COLORS = ["#38bdf8", "#f59e0b", "#a78bfa", "#34d399", "#f472b6", "#fb923c", "#94a3b8", "#facc15"]


PLOT_CONFIG = {
    "displaylogo": False, "scrollZoom": True,
    "modeBarButtonsToAdd": ["drawline", "drawopenpath", "drawclosedpath", "drawrect", "drawcircle", "eraseshape"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}


def pchart(fig, **kw):
    """Plotly chart with drawing tools (line, free draw, shapes, eraser) in the toolbar."""
    fig.update_layout(newshape=dict(line=dict(color="#f59e0b", width=2)))
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG, **kw)


# ============================================================================
# PAYOFF THROUGH TIME AND EXPIRY-DAY GAMMA
# ============================================================================
def pnl_at(R: dict, ix: int, S: np.ndarray) -> np.ndarray:
    """Strategy P&L over a spot ladder S at bar ix, using each leg's own IV and time left at that bar."""
    ts = R["grid"]["ts"]
    tot = np.zeros_like(S, dtype=float)
    for L in R["legs"]:
        e0 = float(L["prices"][0])
        if ix < L["start_idx"]:
            continue
        if ix > L["end_idx"]:
            tot += L["sign"] * (float(L["prices"][L["end_idx"]]) - e0) * L["qty"]
            continue
        T = max((L["exp_close"] - ts.iloc[ix]).total_seconds() / (365 * 86400), 0.0)
        iv = L["iv_leg"][ix] / 100.0
        iv = iv if np.isfinite(iv) else 0.15
        v = _bs_arr(L["type"] == "CE", S, L["K"], np.full_like(S, T), np.full_like(S, iv))
        tot += L["sign"] * (v - e0) * L["qty"]
    return tot


def render_hist_payoff(R: dict):
    grid, legs = R["grid"], R["legs"]
    ts = grid["ts"]
    first, last = min(L["start_idx"] for L in legs), max(L["end_idx"] for L in legs)
    if "greeks_net" not in R or any("iv_leg" not in L for L in legs):
        R["greeks_net"] = attach_greeks(legs, grid)
    st.markdown('<div class="hx-sec">Payoff through the trade</div>', unsafe_allow_html=True)
    fmt = lambda i: ts.iloc[i].strftime("%d %b %H:%M")
    ix = st.select_slider("Payoff at", options=list(range(first, last + 1)), value=last, format_func=fmt, key="pay_ix",
                          label_visibility="collapsed")
    s0 = float(grid["spot"].iloc[first])
    S = np.linspace(s0 * 0.93, s0 * 1.07, 281)
    f = go.Figure()
    f.add_trace(go.Scatter(x=S, y=pnl_at(R, first, S), mode="lines", name=f"At entry ({fmt(first)})",
                           line=dict(color="#94a3b8", width=1.6, dash="dot")))
    cur = pnl_at(R, ix, S)
    f.add_trace(go.Scatter(x=S, y=np.where(cur >= 0, cur, 0), mode="none", fill="tozeroy", fillcolor="rgba(22,163,122,0.16)",
                           hoverinfo="skip", showlegend=False))
    f.add_trace(go.Scatter(x=S, y=np.where(cur < 0, cur, 0), mode="none", fill="tozeroy", fillcolor="rgba(229,72,77,0.16)",
                           hoverinfo="skip", showlegend=False))
    f.add_trace(go.Scatter(x=S, y=cur, mode="lines", name=f"At {fmt(ix)}", line=dict(color="#5aa2ff", width=2.6),
                           hovertemplate="Spot %{x:,.0f}<br>₹%{y:,.0f}<extra></extra>"))
    if len({L["expiry"] for L in legs}) == 1:
        xp = np.zeros_like(S)
        for L in legs:
            intr = np.maximum(S - L["K"], 0) if L["type"] == "CE" else np.maximum(L["K"] - S, 0)
            xp += L["sign"] * (intr - L["prices"][0]) * L["qty"]
        f.add_trace(go.Scatter(x=S, y=xp, mode="lines", name="At expiry", line=dict(color="#f59e0b", width=1.8, dash="dash")))
    path = np.arange(first, ix + 1)
    f.add_trace(go.Scatter(x=grid["spot"].iloc[path], y=R["pnl"][path], mode="lines+markers", name="Actual path",
                           line=dict(color="#e2e8f0", width=1.2), marker=dict(size=4, color=path, colorscale="Viridis"),
                           hovertemplate="%{x:,.0f}<br>₹%{y:,.0f}<extra>Actual</extra>"))
    f.add_trace(go.Scatter(x=[float(grid["spot"].iloc[ix])], y=[float(R["pnl"][ix])], mode="markers", name="Now",
                           marker=dict(size=11, color="#f2b84b", line=dict(color="#111", width=2))))
    f.add_hline(y=0, line_color="rgba(148,163,184,0.6)", line_width=1)
    for L in legs:
        f.add_vline(x=L["K"], line=dict(color="rgba(245,158,11,.45)", width=1, dash="dot"))
    f.update_layout(height=430, margin=dict(l=8, r=8, t=10, b=8), template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.14), xaxis_title="Spot", hovermode="closest")
    f.update_yaxes(gridcolor="rgba(148,163,184,0.15)", zeroline=False, tickprefix="₹")
    f.update_xaxes(showgrid=False)
    pchart(f)
    st.caption("Grey dotted: payoff if spot moved right after entry. Blue: payoff at the chosen time, using each leg's own implied vol "
               "and time left. Amber dashed: at expiry (single expiry only). The white path with dots is what spot and P&L actually did, "
               "and the gold dot is the chosen time. Dotted verticals are your strikes.")


def expiry_day_series(cfg: dict, L: dict, day: date, lot: int) -> pd.DataFrame:
    src, sym, interval = cfg["source"], cfg["symbol"], cfg["interval"]
    code = code_for_day(L["flag"], day, L["expiry"], sym)
    if code is None:
        raise RuntimeError("Could not work out the expiry code for this day.")
    offs = list(range(-GEX_N, GEX_N + 1))
    data = {}
    for o in offs:
        fc = to_frame(fetch_cached(src, sym, day.isoformat(), strike_str(o), "CALL", interval, L["flag"], code), "CALL")
        fp = to_frame(fetch_cached(src, sym, day.isoformat(), strike_str(o), "PUT", interval, L["flag"], code), "PUT")
        data[o] = (fc[~fc["ts"].duplicated()].set_index("ts"), fp[~fp["ts"].duplicated()].set_index("ts"))
    idx = data[0][0].index.intersection(data[0][1].index)
    idx = idx[[t.date() == day for t in idx]].sort_values()
    if len(idx) < 5:
        raise RuntimeError("Dhan returned too few bars for that day.")
    n, m = len(idx), len(offs)
    S = data[0][0].reindex(idx)["spot"].to_numpy(dtype=float, copy=True)
    T = np.maximum(np.array([(datetime.combine(L["expiry"], dtime(15, 30)) - t).total_seconds() for t in idx]) / (365 * 86400), 0.0)
    nv = lambda a: np.where(np.isfinite(a), np.where(a > 1, a / 100.0, a), 0.15)
    K, CG, PG = np.zeros((m, n)), np.zeros((m, n)), np.zeros((m, n))
    gamma0 = np.zeros(n)
    for j, o in enumerate(offs):
        c, p = data[o][0].reindex(idx), data[o][1].reindex(idx)
        k = c["strike"].to_numpy(dtype=float, copy=True)
        k = np.where(np.isfinite(k), k, np.nanmedian(k) if np.isfinite(k).any() else S)
        K[j] = k
        gc = greeks_arr(True, S, k, T, np.maximum(nv(c["iv"].to_numpy(dtype=float, copy=True)), 0.05))["gamma"]
        gp = greeks_arr(False, S, k, T, np.maximum(nv(p["iv"].to_numpy(dtype=float, copy=True)), 0.05))["gamma"]
        CG[j] = np.nan_to_num(c["oi"].to_numpy(dtype=float, copy=True)) * gc * S ** 2 * lot / GEX_SCALE
        PG[j] = -np.nan_to_num(p["oi"].to_numpy(dtype=float, copy=True)) * gp * S ** 2 * lot / GEX_SCALE
        if o == 0:
            gamma0 = gc
    c0, p0 = data[0][0].reindex(idx)["close"].to_numpy(dtype=float, copy=True), data[0][1].reindex(idx)["close"].to_numpy(dtype=float, copy=True)
    straddle = pd.Series(c0 + p0).ffill().bfill().to_numpy(dtype=float, copy=True)
    net = CG.sum(0) + PG.sum(0)
    flip, cw, pw = np.full(n, np.nan), np.zeros(n), np.zeros(n)
    for t in range(n):
        order = np.argsort(K[:, t])
        ks, nt = K[order, t], (CG[:, t] + PG[:, t])[order]
        best = None
        for a in range(m - 1):
            if nt[a] * nt[a + 1] < 0:
                fl = ks[a] + (ks[a + 1] - ks[a]) * abs(nt[a]) / (abs(nt[a]) + abs(nt[a + 1]))
                if best is None or abs(fl - S[t]) < abs(best - S[t]):
                    best = fl
        flip[t] = best if best is not None else np.nan
        cw[t], pw[t] = K[int(np.argmax(CG[:, t])), t], K[int(np.argmin(PG[:, t])), t]
    pin = float(K[int(np.argmax(CG[:, 0] - PG[:, 0])), 0])
    dev = np.abs(S - pin) / pin * 100
    left_h = T * 365 * 24
    state = []
    for i in range(n):
        rise = i >= 3 and straddle[i] > straddle[i - 3] * 1.04
        fall = i >= 3 and straddle[i] < straddle[i - 3] * 0.97
        if rise and dev[i] > 0.3:
            state.append("Breakout")
        elif rise:
            state.append("Trigger")
        elif dev[i] > 0.3 and fall:
            state.append("Late")
        elif dev[i] < 0.15 and left_h[i] < 3.5:
            state.append("Coiled")
        else:
            state.append("Calm")
    return pd.DataFrame(dict(ts=idx, spot=S, pin=pin, dev_pct=dev, straddle=straddle, atm_gamma=gamma0, net_gex=net, flip=flip,
                             call_wall=cw, put_wall=pw, hours_left=left_h, state=state))


STATE_COL = {"Coiled": "rgba(90,162,255,0.16)", "Trigger": "rgba(245,158,11,0.20)", "Breakout": "rgba(229,72,77,0.22)",
             "Late": "rgba(148,163,184,0.14)"}


def render_expiry_gamma(R: dict):
    grid, legs, cfg = R["grid"], R["legs"], R["cfg"]
    lot = int(cfg.get("lot") or SYMBOLS[cfg["symbol"]]["lot"])
    days = sorted({t.date() for t in grid["ts"]})
    exp_days = [d for d in days if any(L["expiry"] == d for L in legs)]
    default = exp_days[0] if exp_days else days[-1]
    c1, c2 = st.columns([1, 2])
    day = c1.selectbox("Day to analyse", days, index=days.index(default), format_func=lambda d: f"{d:%a %d %b %Y}" +
                       ("  (expiry)" if d in exp_days else ""), key="eg_day")
    cands = sorted([L for L in legs if L["expiry"] >= day], key=lambda L: L["expiry"])
    if not cands:
        st.info("No leg expires on or after this day.")
        return
    store = R.setdefault("exp_series", {})
    c2.caption("Reads ATM-10 to ATM+10 for the whole day (about 42 Dhan calls, cached). The straddle, ATM gamma, net GEX, flip and walls "
               "are computed bar by bar.")
    if c1.button("Load expiry-day analysis", key="eg_go") and day not in store:
        try:
            with st.spinner("Reading the option chain for the day"):
                store[day] = expiry_day_series(cfg, cands[0], day, lot)
        except Exception as e:
            st.error(f"Could not build the expiry-day view: {e}")
            return
    if day not in store:
        st.info("Press 'Load expiry-day analysis' to build the straddle, gamma and GEX view for this day.")
        return
    D = store[day]
    from plotly.subplots import make_subplots
    f = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.34, 0.22, 0.22, 0.22],
                      subplot_titles=["Spot with pin, flip and walls", "ATM straddle price", "ATM gamma", "Net GEX (Rs bn per 1%)"])
    f.add_trace(go.Scatter(x=D["ts"], y=D["spot"], name="Spot", line=dict(color="#257de0", width=2)), 1, 1)
    f.add_trace(go.Scatter(x=D["ts"], y=D["pin"], name="Pin strike", line=dict(color="#94a3b8", width=1.4, dash="dash")), 1, 1)
    f.add_trace(go.Scatter(x=D["ts"], y=D["flip"], name="Gamma flip", line=dict(color="#f59e0b", width=1.4, dash="dot")), 1, 1)
    f.add_trace(go.Scatter(x=D["ts"], y=D["call_wall"], name="Call wall", line=dict(color="#10b981", width=1, dash="dot")), 1, 1)
    f.add_trace(go.Scatter(x=D["ts"], y=D["put_wall"], name="Put wall", line=dict(color="#ef4444", width=1, dash="dot")), 1, 1)
    f.add_trace(go.Scatter(x=D["ts"], y=D["straddle"], name="Straddle", line=dict(color="#f47230", width=2), showlegend=False), 2, 1)
    f.add_trace(go.Scatter(x=D["ts"], y=D["atm_gamma"], name="ATM gamma", line=dict(color="#00b894", width=2), showlegend=False), 3, 1)
    f.add_trace(go.Bar(x=D["ts"], y=D["net_gex"], marker_color=["#10b981" if v >= 0 else "#ef4444" for v in D["net_gex"]],
                       showlegend=False), 4, 1)
    run_start = 0
    for i in range(1, len(D) + 1):
        if i == len(D) or D["state"].iloc[i] != D["state"].iloc[run_start]:
            stt = D["state"].iloc[run_start]
            if stt in STATE_COL:
                f.add_vrect(x0=D["ts"].iloc[run_start], x1=D["ts"].iloc[min(i, len(D) - 1)], fillcolor=STATE_COL[stt],
                            line_width=0, layer="below", row="all", col=1)
            run_start = i
    f.update_layout(template="plotly_dark", height=720, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.05), hovermode="x unified")
    f.update_xaxes(showgrid=False)
    f.update_yaxes(gridcolor="rgba(148,163,184,.15)")
    pchart(f)
    cnt = D["state"].value_counts()
    chips = "".join(f'<span class="hx-chip">{k} <b>{int(cnt.get(k, 0))}</b> bars</span>' for k in ("Coiled", "Trigger", "Breakout", "Late", "Calm"))
    st.markdown(f'<div class="hx-chips">{chips}</div>', unsafe_allow_html=True)
    show = D.assign(time=D["ts"].dt.strftime("%H:%M"))[["time", "state", "spot", "dev_pct", "straddle", "atm_gamma", "net_gex", "flip", "call_wall", "put_wall"]]
    with st.expander("Bar-by-bar signals"):
        st.dataframe(show.round(3), hide_index=True, width="stretch", height=320)
        st.download_button("Download signals as CSV", show.to_csv(index=False).encode(), "expiry_gamma_signals.csv", "text/csv")
    with st.expander("How the states are decided"):
        st.markdown("- **Coiled**: spot within 0.15% of the pin strike (the strike with the largest gamma exposure at the open) and under 3.5 hours left.\n"
                    "- **Trigger**: ATM straddle up more than 4% over the last 3 bars while spot is still within 0.3% of the pin.\n"
                    "- **Breakout**: straddle rising as above and spot more than 0.3% away from the pin.\n"
                    "- **Late**: spot more than 0.3% from the pin but the straddle down more than 3% over 3 bars.\n"
                    "- Net GEX below zero means dealer hedging tends to amplify moves. These thresholds are starting points to test, not forecasts.")


def _gkpi(label, value, sub, tone):
    col = {"pos": "#34d399", "neg": "#f87171", "neu": "#e2e8f0"}[tone]
    return (f'<div style="flex:1;min-width:190px;background:rgba(148,163,184,.08);border:1px solid rgba(148,163,184,.18);'
            f'border-radius:12px;padding:12px 14px"><div style="font-size:.72rem;letter-spacing:.06em;text-transform:uppercase;'
            f'color:#94a3b8">{label}</div><div style="font-size:1.55rem;font-weight:700;color:{col};margin:2px 0">{value}</div>'
            f'<div style="font-size:.78rem;color:#cbd5e1;line-height:1.35">{sub}</div></div>')


def _greek_story(k, v, sym, lot=1):
    a = abs(v)
    if k == "delta":
        return (f"Gains about {money(a)} for each 1 point rise in {sym}" if v > 0 else
                f"Loses about {money(a)} for each 1 point rise in {sym}") if a > 0.5 else "Almost direction neutral", ("pos" if v > 0 else "neg")
    if k == "gamma":
        return ("Delta grows as price moves: big moves help" if v > 0 else "Delta works against you as price moves: big moves hurt"), ("pos" if v > 0 else "neg")
    if k == "theta":
        return (f"Earns about {money(a)} per day from time decay" if v > 0 else f"Pays about {money(a)} per day to time decay"), ("pos" if v > 0 else "neg")
    return (f"Gains about {money(a)} if IV rises 1 point" if v > 0 else f"Loses about {money(a)} if IV rises 1 point"), ("pos" if v > 0 else "neg")


def render_greeks(R: dict):
    grid, legs = R["grid"], R["legs"]
    if "greeks_net" not in R or any("g" not in L for L in legs):
        R["greeks_net"] = attach_greeks(legs, grid)      # result came from an older run: compute now
    lot = int(R["cfg"].get("lot") or SYMBOLS[R["cfg"]["symbol"]]["lot"])
    basis = st.radio("Show Greeks as", ["Per lot", "Total quantity"], horizontal=True, key="greeks_basis",
                     help=f"Per lot divides the position by the lot size ({lot}). Net delta of 1.5 then means the position behaves like "
                          f"1.5 lots of the index future. Total quantity shows the whole position in units.")
    sc = 1.0 / lot if basis == "Per lot" else 1.0
    net = {k: v * sc for k, v in R["greeks_net"].items()}
    legs = [dict(L, g={k: v * sc for k, v in L["g"].items()}) for L in legs]
    ts, sym = grid["ts"], R["cfg"]["symbol"]
    unit = "per lot" if basis == "Per lot" else "total"
    first, last = min(L["start_idx"] for L in legs), max(L["end_idx"] for L in legs)
    fmt = lambda ix: ts.iloc[ix].strftime("%d %b %H:%M")

    st.markdown('<div class="hx-sec">Snapshot</div>', unsafe_allow_html=True)
    ix = st.select_slider("Look at the position at", options=list(range(first, last + 1)), value=last, format_func=fmt,
                          key="greeks_ix", label_visibility="collapsed")
    st.caption(f"Position at {fmt(ix)} with {sym} at {grid['spot'].iloc[ix]:,.0f}. Drag to see how the risk changes through the trade.")
    cards = []
    for k, (title, _) in GREEK_META.items():
        v = float(net[k][ix])
        story, tone = _greek_story(k, v * (lot if basis == "Per lot" else 1), sym)
        val = f"{v:,.4f}" if k == "gamma" else f"{v:,.2f}" if k == "delta" else f"{v:,.0f}"
        cards.append(_gkpi(title, val, story, tone))
    st.markdown(f'<div style="display:flex;gap:10px;flex-wrap:wrap;margin:6px 0 14px">{"".join(cards)}</div>', unsafe_allow_html=True)

    gk = st.radio("Greek", list(GREEK_META), format_func=lambda k: GREEK_META[k][0], horizontal=True, key="greeks_pick")
    title, desc = GREEK_META[gk]
    st.caption(f"{desc}. Shown {unit}" + (f" (1 lot = {lot} units)." if basis == "Per lot" else "."))

    # Left: by strike at the snapshot. Right: across spot
    c1, c2 = st.columns(2)
    act = [L for L in legs if L["start_idx"] <= ix <= L["end_idx"]]
    with c1:
        st.markdown("**Strike by strike**")
        if not act:
            st.info("No leg is open at this time.")
        else:
            act = sorted(act, key=lambda L: L["K"])
            xs = [f"{L['K']:.0f} {L['type']}<br>{L['act'].title()}" for L in act]
            ys = [float(L["g"][gk][ix]) for L in act]
            f = go.Figure(go.Bar(x=xs, y=ys, marker_color=["#34d399" if y >= 0 else "#f87171" for y in ys],
                                 text=[f"{y:,.4f}" if gk == "gamma" else f"{y:,.2f}" if gk == "delta" else f"{y:,.0f}" for y in ys],
                                 textposition="outside", cliponaxis=False))
            f.update_layout(template="plotly_dark", height=380, margin=dict(l=10, r=10, t=20, b=10), paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
            f.update_yaxes(gridcolor="rgba(148,163,184,.15)", zeroline=True, zerolinecolor="rgba(148,163,184,.5)")
            pchart(f)
    with c2:
        st.markdown(f"**{title} if {sym} moves from here**")
        if act:
            S0 = float(grid["spot"].iloc[ix])
            Sg = np.linspace(S0 * 0.94, S0 * 1.06, 81)
            tot = np.zeros_like(Sg)
            for L in act:
                T = max((L["exp_close"] - ts.iloc[ix]).total_seconds() / (365 * 86400), 0.0)
                iv = L["iv_leg"][ix] / 100.0
                if not np.isfinite(iv):
                    iv = 0.15
                g = greeks_arr(L["type"] == "CE", Sg, L["K"], np.full_like(Sg, T), np.full_like(Sg, iv))
                tot += g[gk] * L["sign"] * L["qty"] * sc
            f = go.Figure(go.Scatter(x=Sg, y=tot, mode="lines", line=dict(color="#38bdf8", width=2.5), fill="tozeroy",
                                     fillcolor="rgba(56,189,248,.12)", hovertemplate="%{x:,.0f}<br>%{y:,.3f}<extra></extra>"))
            f.add_vline(x=S0, line=dict(color="#e2e8f0", dash="dash"), annotation_text="Now")
            for L in act:
                f.add_vline(x=L["K"], line=dict(color="rgba(245,158,11,.6)", width=1, dash="dot"),
                            annotation_text=f"{L['K']:.0f}", annotation_position="top")
            f.update_layout(template="plotly_dark", height=380, margin=dict(l=10, r=10, t=20, b=10), paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)", showlegend=False, xaxis_title=f"{sym} level")
            f.update_yaxes(gridcolor="rgba(148,163,184,.15)", zeroline=True, zerolinecolor="rgba(148,163,184,.5)")
            pchart(f)

    st.markdown(f'<div class="hx-sec">{title} through the trade</div>', unsafe_allow_html=True)
    f = go.Figure()
    multi = len(legs) > 1
    f.add_trace(go.Scatter(x=ts, y=net[gk], mode="lines", name="Net position", line=dict(color="#e2e8f0", width=2.6),
                           fill="tozeroy", fillcolor="rgba(226,232,240,.07)",
                           hovertemplate="%{x|%d %b %H:%M}<br>%{y:,.3f}<extra>Net</extra>"))
    if multi:
        for j, L in enumerate(legs):
            f.add_trace(go.Scatter(x=ts, y=L["g"][gk], mode="lines", name=f"{L['act'].title()} {L['K']:.0f} {L['type']}",
                                   line=dict(color=LEG_COLORS[j % 8], width=1.3),
                                   hovertemplate="%{y:,.3f}<extra>" + f"{L['K']:.0f} {L['type']}" + "</extra>"))
    f.add_vline(x=ts.iloc[ix], line=dict(color="#f59e0b", dash="dot"))
    f.update_layout(template="plotly_dark", height=340, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.15), hovermode="x unified")
    f.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[15.5, 9.25], pattern="hour")], showgrid=False)
    f.update_yaxes(gridcolor="rgba(148,163,184,.15)", zeroline=True, zerolinecolor="rgba(148,163,184,.5)")
    pchart(f)

    with st.expander("Entry versus exit table"):
        rows = []
        for L in legs:
            for tag, i2 in (("Entry", L["start_idx"]), ("Exit", L["end_idx"])):
                rows.append({"Leg": f"{L['i'] + 1}. {L['act']} {L['name']}", "At": tag, "Time": fmt(i2),
                             "IV %": round(float(L["iv_leg"][i2]), 1) if np.isfinite(L["iv_leg"][i2]) else None,
                             "Delta": round(float(L["g"]["delta"][i2]), 2), "Gamma": round(float(L["g"]["gamma"][i2]), 5),
                             "Theta/day": round(float(L["g"]["theta"][i2]), 0), "Vega/pt": round(float(L["g"]["vega"][i2]), 0)})
        for tag, i2 in (("Entry", first), ("Exit", last)):
            rows.append({"Leg": "NET POSITION", "At": tag, "Time": fmt(i2), "IV %": None,
                         "Delta": round(float(net["delta"][i2]), 2), "Gamma": round(float(net["gamma"][i2]), 4),
                         "Theta/day": round(float(net["theta"][i2]), 0), "Vega/pt": round(float(net["vega"][i2]), 0)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Black-Scholes Greeks at each leg's own implied vol, solved from its price on every bar, times side and quantity. "
               "A leg counts only between its entry and exit. Bars priced by estimate or held last trade give approximate IV.")


def render_gex(R: dict):
    if "gex" not in R and R["cfg"].get("gex"):
        st.info("This result was made before the GEX feature. Click Fetch and replay again to build it.")
        return
    if not R["cfg"].get("gex"):
        st.info("GEX summary is switched off. Tick 'GEX summary at entry and exit' in the sidebar and run again.")
        return
    if R.get("gex_err") or not R.get("gex"):
        st.warning(f"GEX could not be built: {R.get('gex_err') or 'no data'}. The replay results are unaffected.")
        return
    G = R["gex"]
    sums = {k: gex_summary(v) for k, v in G.items()}
    cols = st.columns(len(G))
    for col, (k, sm) in zip(cols, sums.items()):
        with col:
            df = G[k]
            st.markdown(f"**{k}** · {df.attrs['ts']:%d %b %H:%M} · spot {sm['spot']:,.0f}")
            cls = "pos" if sm["net"] > 0 else "neg"
            st.markdown(f'<div class="hx-chips"><span class="hx-chip">Net GEX <b class="{cls}">{sm["net"]:,.2f}</b></span>'
                        f'<span class="hx-chip">Call GEX <b>{sm["call"]:,.2f}</b></span><span class="hx-chip">Put GEX <b>{sm["put"]:,.2f}</b></span></div>',
                        unsafe_allow_html=True)
            st.markdown(f'<div class="hx-chips"><span class="hx-chip">Regime <b>{sm["regime"]}</b></span>'
                        f'<span class="hx-chip">Gamma flip <b>{"%.0f" % sm["flip"] if sm["flip"] else "none in range"}</b></span>'
                        f'<span class="hx-chip">Call wall <b>{sm["call_wall"]}</b></span><span class="hx-chip">Put wall <b>{sm["put_wall"]}</b></span></div>',
                        unsafe_allow_html=True)
            f = go.Figure()
            d = df.sort_values("strike")
            f.add_trace(go.Bar(y=d["strike"], x=d["call_gex"], orientation="h", name="Call GEX", marker_color="#10b981"))
            f.add_trace(go.Bar(y=d["strike"], x=d["put_gex"], orientation="h", name="Put GEX", marker_color="#ef4444"))
            f.add_hline(y=sm["spot"], line=dict(color="#e2e8f0", dash="dash"), annotation_text="Spot")
            if sm["flip"]:
                f.add_hline(y=sm["flip"], line=dict(color="#f59e0b", dash="dot"), annotation_text="Flip")
            for L in R["legs"]:
                f.add_hline(y=L["K"], line=dict(color="#38bdf8", width=1), annotation_text=f"{L['act'][0]} {L['K']:.0f}{L['type']}",
                            annotation_position="bottom right")
            f.update_layout(template="plotly_dark", barmode="relative", height=440, margin=dict(l=10, r=10, t=10, b=10),
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.1),
                            xaxis_title="GEX (Rs bn per 1% move)")
            f.update_yaxes(type="category" if False else "linear")
            pchart(f)
            rel = []
            for L in R["legs"]:
                where = "above" if L["K"] > sm["spot"] else "below" if L["K"] < sm["spot"] else "at"
                note = f"{L['act']} {L['K']:.0f} {L['type']} is {abs(L['K'] - sm['spot']):,.0f} points {where} spot"
                if sm["flip"]:
                    note += f", {'above' if L['K'] > sm['flip'] else 'below'} the flip"
                rel.append(note)
            st.caption(" | ".join(rel))



def render_daily(R: dict):
    g = R["grid"].copy()
    g["pnl"] = R["pnl"]
    g["day"] = g["ts"].dt.date
    rows, prev = [], 0.0
    for d, x in g.groupby("day"):
        close = float(x["pnl"].iloc[-1])
        ch = close - prev
        prev = close
        rows.append([f"{d:%a %d %b}", str(len(x)), f"{x['spot'].iloc[0]:,.2f}", f"{x['spot'].iloc[-1]:,.2f}",
                     money(x["pnl"].max()), money(x["pnl"].min()),
                     f'<span class="{cls(close)}">{money(close, True)}</span>',
                     f'<span class="{cls(ch)}">{money(ch, True)}</span>'])
    st.markdown(html_table(["Date", "Bars", "Spot open", "Spot close", "P&L high", "P&L low", "P&L close", "Day change"],
                           rows, ["l", "r", "r", "r", "r", "r", "r", "r"]), unsafe_allow_html=True)


def bars_dataframe(R: dict) -> pd.DataFrame:
    df = pd.DataFrame({"Time": R["grid"]["ts"], "Spot": R["grid"]["spot"].round(2)})
    for L in R["legs"]:
        df[f"{L['act'][0]} {L['K']} {L['type']}"] = L["prices"].round(2)
    df["P&L"] = R["pnl"].round(0)
    df["Estimated"] = np.any([L["est"] for L in R["legs"]], axis=0)
    return df


# ============================================================================
# STYLE
# ============================================================================
STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
:root{
  --hx-pos:#16a37a; --hx-neg:#e5484d; --hx-amber:#d69e2e; --hx-accent:var(--primary-color,#5aa2ff);
  --hx-card:var(--secondary-background-color,#121b26); --hx-line:rgba(148,163,184,.22);
  --hx-muted:rgba(148,163,184,.95); --hx-mono:'IBM Plex Mono',ui-monospace,Menlo,monospace;
}
html, body, [class*="css"], .stMarkdown { font-family:'IBM Plex Sans',sans-serif; }
.block-container{ padding-top:2.2rem; max-width:1400px; }
h1{ font-weight:600 !important; letter-spacing:-.015em; }
.hx-chips{ display:flex; flex-wrap:wrap; gap:8px; margin:6px 0 14px; }
.hx-chip{ font-size:12.5px; padding:4px 11px; border-radius:999px; border:1px solid var(--hx-line); color:var(--hx-muted); background:var(--hx-card); }
.hx-chip.strong{ color:inherit; font-weight:600; }
.hx-chip.live{ color:var(--hx-pos); border-color:var(--hx-pos); }
.hx-chip.sim{ color:var(--hx-amber); border-color:var(--hx-amber); }
.hx-hero{ display:grid; grid-template-columns:minmax(260px,340px) 1fr; gap:14px; margin-bottom:14px; }
@media (max-width:900px){ .hx-hero{ grid-template-columns:1fr; } }
.hx-main{ background:var(--hx-card); border:1px solid var(--hx-line); border-radius:14px; padding:18px 20px 12px; position:relative; overflow:hidden; }
.hx-main::before{ content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:var(--hx-line); }
.hx-main.pos::before{ background:var(--hx-pos); } .hx-main.neg::before{ background:var(--hx-neg); }
.hx-main .k, .hx-kpi .k{ font-size:11.5px; text-transform:uppercase; letter-spacing:.07em; color:var(--hx-muted); }
.hx-main .big{ font:500 40px/1.15 var(--hx-mono); margin:6px 0 8px; font-variant-numeric:tabular-nums; }
.hx-kpis{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:10px; }
.hx-kpi{ background:var(--hx-card); border:1px solid var(--hx-line); border-radius:12px; padding:12px 14px; }
.hx-kpi .v{ font:500 22px/1.25 var(--hx-mono); margin-top:4px; white-space:nowrap; font-variant-numeric:tabular-nums; }
.hx-kpi .s{ font-size:12px; color:var(--hx-muted); margin-top:2px; }
.pos{ color:var(--hx-pos); } .neg{ color:var(--hx-neg); } .flat{ color:inherit; }
.hx-legs{ display:grid; grid-template-columns:repeat(auto-fill,minmax(270px,1fr)); gap:10px; margin:4px 0 18px; }
.hx-leg{ background:var(--hx-card); border:1px solid var(--hx-line); border-left:4px solid var(--hx-line); border-radius:12px; padding:12px 14px; }
.hx-leg.buy{ border-left-color:var(--hx-pos); } .hx-leg.sell{ border-left-color:var(--hx-neg); }
.hx-leg .top{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
.hx-leg .nm{ font-weight:600; font-size:13.5px; }
.hx-leg .px{ font:400 13px var(--hx-mono); margin:8px 0 2px; display:flex; flex-wrap:wrap; gap:6px; align-items:baseline; }
.hx-leg .px .arr, .hx-leg .px .qty{ color:var(--hx-muted); font-family:'IBM Plex Sans',sans-serif; font-size:12px; }
.hx-leg .px .qty{ flex-basis:100%; }
.hx-leg .pl{ font:500 20px var(--hx-mono); margin:6px 0 8px; }
.hx-leg .bar{ height:4px; border-radius:2px; background:var(--hx-line); overflow:hidden; }
.hx-leg .bar i{ display:block; height:100%; } .hx-leg .bar i.pos{ background:var(--hx-pos); } .hx-leg .bar i.neg{ background:var(--hx-neg); }
.hx-badge{ display:inline-block; font-size:11px; font-weight:600; letter-spacing:.04em; padding:2px 8px; border-radius:5px; color:#fff; }
.hx-badge.buy{ background:var(--hx-pos); } .hx-badge.sell{ background:var(--hx-neg); }
.hx-mini{ font-size:11px; padding:1px 7px; border-radius:999px; border:1px solid var(--hx-line); color:var(--hx-muted); }
.hx-mini.warn{ color:var(--hx-amber); border-color:var(--hx-amber); }
.hx-ev{ font-size:12px; color:var(--hx-muted); } .hx-ev.expiry{ color:var(--hx-amber); font-weight:600; }
.hx-tablewrap{ overflow:auto; border:1px solid var(--hx-line); border-radius:12px; background:var(--hx-card); }
.hx-table{ border-collapse:collapse; width:100%; font-size:13px; }
.hx-table th{ position:sticky; top:0; text-align:left; font-size:11px; text-transform:uppercase; letter-spacing:.06em; color:var(--hx-muted); font-weight:500; padding:10px 14px; border-bottom:1px solid var(--hx-line); background:var(--hx-card); white-space:nowrap; }
.hx-table td{ padding:9px 14px; border-bottom:1px solid var(--hx-line); white-space:nowrap; font-variant-numeric:tabular-nums; }
.hx-table td.r, .hx-table th.r{ text-align:right; font-family:var(--hx-mono); }
.hx-table tr:last-child td{ border-bottom:0; } .hx-table tbody tr:hover{ background:rgba(148,163,184,.07); }
.hx-note{ font-size:12.5px; color:var(--hx-muted); margin:8px 2px; }
.hx-sec{ font-size:12px; text-transform:uppercase; letter-spacing:.08em; color:var(--hx-muted); margin:18px 0 8px; font-weight:600; }
[data-testid="stSidebar"] .stButton button{ border-radius:8px; }
</style>
"""

# ============================================================================
# SIDEBAR: LEG BUILDER (add, duplicate, remove, per-leg expiry)
# ============================================================================
TEMPLATES = {
    "Short straddle":   [("SELL", "CE", 1, "ATM offset", 0), ("SELL", "PE", 1, "ATM offset", 0)],
    "Short strangle":   [("SELL", "CE", 1, "ATM offset", 3), ("SELL", "PE", 1, "ATM offset", -3)],
    "Long straddle":    [("BUY", "CE", 1, "ATM offset", 0), ("BUY", "PE", 1, "ATM offset", 0)],
    "Bull call spread": [("BUY", "CE", 1, "ATM offset", 0), ("SELL", "CE", 1, "ATM offset", 4)],
    "Iron condor":      [("SELL", "CE", 1, "ATM offset", 3), ("SELL", "PE", 1, "ATM offset", -3),
                         ("BUY", "CE", 1, "ATM offset", 6), ("BUY", "PE", 1, "ATM offset", -6)],
    "Calendar spread":  [("SELL", "CE", 1, "ATM offset", 0), ("BUY", "CE", 2, "ATM offset", 0)],
    "Single leg":       [("BUY", "CE", 1, "ATM offset", 0)],
}
MODES = ["Fixed strike", "ATM offset", "Closest premium"]
PX_LIVE = ["Plan default", "Bid/Ask", "Mid", "Last", "Manual"]
PX_AUTO = PX_LIVE[:-1]
VAL_DEFAULT = {"ATM offset": 0.0, "Fixed strike": 0.0, "Closest premium": 100.0}


def _exp_token(code: int) -> str:
    sym = st.session_state.get("symbol", "NIFTY")
    return f"{'Weekly' if SYMBOLS[sym]['weekly'] else 'Monthly'} {code}"


def _base_strike(symbol: str) -> float:
    step = SYMBOLS[symbol]["step"]
    return float(round(SYMBOLS[symbol]["base"] / step) * step)


def _new_leg(act="BUY", typ="CE", code=1, mode="Fixed strike", val=0.0, lots=1, exp=None, after=None):
    if mode == "Fixed strike" and not val:
        val = _base_strike(st.session_state.get("symbol", "NIFTY"))
    lid = st.session_state.get("leg_seq", 0) + 1
    st.session_state["leg_seq"] = lid
    st.session_state[f"act_{lid}"] = act
    st.session_state[f"typ_{lid}"] = typ
    st.session_state[f"exp_{lid}"] = exp or _exp_token(code)
    st.session_state[f"mode_{lid}"] = mode
    st.session_state[f"val_{lid}_{mode}"] = float(val)
    st.session_state[f"lots_{lid}"] = int(lots)
    ids = st.session_state.setdefault("leg_ids", [])
    if after in ids:
        ids.insert(ids.index(after) + 1, lid)
    else:
        ids.append(lid)
    return lid


def _drop_leg_state(lid: int):
    for k in [k for k in st.session_state.keys() if k.endswith(f"_{lid}") or f"_{lid}_" in k]:
        del st.session_state[k]


def cb_add():
    _new_leg("BUY", "CE", 1, "Fixed strike", 0, 1)


def cb_delete(lid):
    st.session_state["leg_ids"].remove(lid)
    _drop_leg_state(lid)


def cb_duplicate(lid):
    ss = st.session_state
    mode = ss[f"mode_{lid}"]
    new = _new_leg(ss[f"act_{lid}"], ss[f"typ_{lid}"], 1, mode, ss.get(f"val_{lid}_{mode}", 0.0), ss[f"lots_{lid}"],
                   exp=ss[f"exp_{lid}"], after=lid)
    for k in ("on", "pxm_l", "pxal", "pxa", "pxax", "pxv", "pxx", "ct", "ten_d", "ten_t", "tex_d", "tex_t"):
        if f"{k}_{lid}" in ss:
            ss[f"{k}_{new}"] = ss[f"{k}_{lid}"]


def cb_template():
    name = st.session_state.get("tpl")
    if name in TEMPLATES:
        for lid in list(st.session_state.get("leg_ids", [])):
            _drop_leg_state(lid)
        st.session_state["leg_ids"] = []
        for act, typ, code, mode, val in TEMPLATES[name]:
            _new_leg(act, typ, code, mode, val, 1)
    st.session_state["tpl"] = "Choose a template"


def cb_clear():
    for lid in list(st.session_state.get("leg_ids", [])):
        _drop_leg_state(lid)
    st.session_state["leg_ids"] = []


def collect_specs(active_only: bool = True) -> List[dict]:
    """Leg specs for the fetch and the analysis. Switched-off legs are left out unless active_only is False."""
    ss = st.session_state
    live = ss.get("app_mode") == "Plan live"
    out = []
    for lid in ss.get("leg_ids", []):
        if active_only and not ss.get(f"on_{lid}", True):
            continue
        mode = ss[f"mode_{lid}"]
        out.append(dict(on=bool(ss.get(f"on_{lid}", True)), act=ss[f"act_{lid}"], type=ss[f"typ_{lid}"], exp=ss[f"exp_{lid}"],
                        cdate=ss.get(f"cdate_{lid}"), mode=mode, val=ss.get(f"val_{lid}_{mode}", 0.0),
                        lots=ss[f"lots_{lid}"],
                        lid=lid,
                        pxm=(ss.get(f"pxm_l_{lid}", "Plan default") if ss.get(f"pxal_{lid}", True) else "Manual") if live else ("Market" if ss.get(f"pxa_{lid}", True) else "Manual"),
                        pxv=float(ss.get(f"pxv_{lid}", 0.0) or 0.0),
                        pxe="Market" if ss.get(f"pxax_{lid}", True) else "Manual", pxx=float(ss.get(f"pxx_{lid}", 0.0) or 0.0),
                        tm=(dict(ten_d=ss[f"ten_d_{lid}"], ten_t=ss[f"ten_t_{lid}"], tex_d=ss[f"tex_d_{lid}"], tex_t=ss[f"tex_t_{lid}"])
                            if (not live and not ss.get("basket_on", True) and f"ten_d_{lid}" in ss) else None)))
    return out


def cb_step(key: str, delta, lo, hi):
    v = float(st.session_state.get(key, 0) or 0) + delta
    v = max(lo, v) if lo is not None else v
    v = min(hi, v) if hi is not None else v
    st.session_state[key] = int(v) if isinstance(delta, int) else float(v)


def _step_input(label: str, key: str, step, lo, hi, help=None, integer: bool = False):
    """Number box with explicit minus and plus buttons (Streamlit hides its own steppers in narrow sidebars)."""
    c0, c1, c2 = st.columns([4, 1, 1], vertical_alignment="bottom")
    kw = dict(key=key, step=step, min_value=lo if integer else (float(lo) if lo is not None else None),
              max_value=hi if integer else (float(hi) if hi is not None else None), help=help)
    if not integer:
        kw["format"] = "%g"
    c0.number_input(label, **kw)
    c1.button("−", key=f"{key}__m", on_click=cb_step, args=(key, -step, lo, hi), use_container_width=True, help=f"Down by {step:g}")
    c2.button("+", key=f"{key}__p", on_click=cb_step, args=(key, step, lo, hi), use_container_width=True, help=f"Up by {step:g}")


def _price_box(label: str, auto_key: str, val_key: str, auto_val):
    """Price box that shows the Dhan price automatically and becomes editable when Auto is unticked."""
    ss = st.session_state
    c1, c2 = st.columns([1, 2.2])
    c1.checkbox("Auto", key=auto_key, help="Tick to use the Dhan bar price. Untick to type your own fill price.")
    if ss[auto_key]:
        shadow = f"{val_key}_auto"
        ss[shadow] = float(auto_val or 0.0)
        c2.number_input(label, key=shadow, disabled=True, format="%.2f",
                        help="Fills in after the first run." if auto_val is None else "Price from the Dhan bar at this fill.")
    else:
        if not ss.get(val_key):
            ss[val_key] = float(auto_val or 0.0)
        c2.number_input(label, min_value=0.0, step=0.05, format="%.2f", key=val_key)


def render_leg_editor(symbol: str, entry_date: date):
    ss = st.session_state
    opts = expiry_options(symbol)
    css = []
    for lid in ss["leg_ids"]:
        col = "#16a37a" if ss.get(f"act_{lid}") == "BUY" else "#e5484d"
        if ss.get(f"on_{lid}", True):
            css.append(f".st-key-legbox_{lid}{{border-left:4px solid {col} !important;}}")
        else:
            css.append(f".st-key-legbox_{lid}{{border-left:4px solid rgba(148,163,184,.5) !important;opacity:.5;}}")
    st.markdown(f"<style>{''.join(css)}</style>", unsafe_allow_html=True)

    if ss.get("_fx_sym") is None:
        ss["_fx_sym"] = symbol
    elif ss["_fx_sym"] != symbol:                      # underlying changed: move fixed strikes to the new index level
        ss["_fx_sym"] = symbol
        for _l in ss["leg_ids"]:
            if ss.get(f"mode_{_l}") == "Fixed strike":
                ss[f"val_{_l}_Fixed strike"] = _base_strike(symbol)
    for n, lid in enumerate(list(ss["leg_ids"]), start=1):
        if ss.get(f"exp_{lid}") not in opts:          # underlying changed, keep a valid choice
            ss[f"exp_{lid}"] = "Weekly 1" if "Weekly 1" in opts else "Monthly 1"
        with st.container(border=True, key=f"legbox_{lid}"):
            h1, h2, h3 = st.columns([5, 1, 1])
            ss.setdefault(f"on_{lid}", True)
            ss.setdefault(f"ct_{lid}", False)
            h1.toggle(f"Leg {n}", key=f"on_{lid}", help="Switch a leg off to leave it out of the fetch and the analysis. "
                                                       "Its settings are kept.")
            h2.button("⧉", key=f"dup_{lid}", help="Duplicate this leg", on_click=cb_duplicate, args=(lid,))
            h3.button("✕", key=f"del_{lid}", help="Remove this leg", on_click=cb_delete, args=(lid,))
            c1, c2 = st.columns(2)
            c1.radio("Action", ["BUY", "SELL"], key=f"act_{lid}", horizontal=True, label_visibility="collapsed",
                     format_func=str.title)
            c2.radio("Type", ["CE", "PE"], key=f"typ_{lid}", horizontal=True, label_visibility="collapsed")

            def lab(t, _opts=opts):
                if t == "Custom date":
                    return "Custom date"
                try:
                    return f"{t} · {resolve_expiry(symbol, t, None, entry_date)[1]:%a %d %b}"
                except Exception:
                    return t
            st.selectbox("Expiry", opts, key=f"exp_{lid}", format_func=lab)
            if ss[f"exp_{lid}"] == "Custom date":
                st.date_input("Expiry date", value=entry_date, key=f"cdate_{lid}", min_value=entry_date)
            _ak = f"val_{lid}_ATM offset"
            if ss.get(f"mode_{lid}") == "ATM offset" and abs(float(ss.get(_ak, 0) or 0)) > UI_MAX_OFFSET:
                # a strike was typed into the steps box: treat it as a fixed strike
                ss[f"val_{lid}_Fixed strike"] = float(ss[_ak])
                ss[_ak] = 0.0
                ss[f"mode_{lid}"] = "Fixed strike"
            st.selectbox("Strike selection", MODES, key=f"mode_{lid}")
            mode = ss[f"mode_{lid}"]
            if mode == "ATM offset":
                _step_input("Steps from ATM", f"val_{lid}_{mode}", 1.0, -float(UI_MAX_OFFSET), float(UI_MAX_OFFSET),
                            help="Number of strikes from ATM: CE +3 is three strikes above spot, PE -3 is three below. "
                                 "To enter an exact strike such as 26300, use 'Fixed strike'.")
            elif mode == "Fixed strike":
                step = SYMBOLS[symbol]["step"]
                if f"val_{lid}_{mode}" not in ss:
                    ss[f"val_{lid}_{mode}"] = float(round(SYMBOLS[symbol]["base"] / step) * step)
                _step_input("Strike", f"val_{lid}_{mode}", float(step), 1.0, None,
                            help="The exact strike to replay. Use − and + to move one strike at a time, or type any listed strike.")
            else:
                if f"val_{lid}_{mode}" not in ss:
                    ss[f"val_{lid}_{mode}"] = VAL_DEFAULT[mode]
                _step_input("Target premium (₹)", f"val_{lid}_{mode}", 5.0, 0.0, None)
            _step_input("Lots", f"lots_{lid}", 1, 1, None, integer=True)
            if ss.get("app_mode") == "Plan live":
                if ss.get(f"pxm_l_{lid}") not in PX_AUTO:
                    ss[f"pxm_l_{lid}"] = "Plan default"
                ss.setdefault(f"pxal_{lid}", True)
                ss.setdefault(f"pxv_{lid}", 0.0)
                auto = ss.get("auto_px_live", {}).get(lid)
                st.selectbox("Auto price from", PX_AUTO, key=f"pxm_l_{lid}", disabled=not ss[f"pxal_{lid}"],
                             help="Plan default follows the 'Entry price' setting above. Bid/Ask means buys at the ask and "
                                  "sells at the bid. Used while Auto is ticked.")
                _price_box("Entry price (₹)", f"pxal_{lid}", f"pxv_{lid}", auto[1] if auto else None)
            else:
                ss.setdefault(f"pxa_{lid}", True)
                ss.setdefault(f"pxax_{lid}", True)
                auto = ss.get("auto_px", {}).get(lid, (None, None))
                _price_box("Entry price (₹)", f"pxa_{lid}", f"pxv_{lid}", auto[0])
                _price_box("Exit price (₹)", f"pxax_{lid}", f"pxx_{lid}", auto[1])
                if not ss.get("basket_on", True):
                    ss.setdefault(f"ten_d_{lid}", ss.get("g_entry_date", date.today()))
                    ss.setdefault(f"ten_t_{lid}", ss.get("g_entry_time", dtime(9, 20)))
                    ss.setdefault(f"tex_d_{lid}", ss.get("g_exit_date", date.today()))
                    ss.setdefault(f"tex_t_{lid}", ss.get("g_exit_time", dtime(13, 30)))
                    t1, t2 = st.columns(2)
                    t1.date_input("Leg entry date", key=f"ten_d_{lid}", max_value=date.today())
                    t2.time_input("Leg entry time", key=f"ten_t_{lid}", step=60)
                    t1.date_input("Leg exit date", key=f"tex_d_{lid}", max_value=date.today())
                    t2.time_input("Leg exit time", key=f"tex_t_{lid}", step=60)
    b1, b2 = st.columns([3, 1])
    b1.button("＋ Add a leg", on_click=cb_add, width="stretch", disabled=len(ss["leg_ids"]) >= 8,
              help="Up to 8 legs")
    b2.button("Clear", on_click=cb_clear, width="stretch", help="Remove all legs")


# ============================================================================
# LIVE TRADE PLANNER (plan only, no orders are ever sent)
# ============================================================================
CHAIN_MIN_INTERVAL = 3.2     # Dhan allows about one option chain request per 3 seconds
RATE = 0.07
PLAN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_plans.json")
PLAN_PATH = "plans/saved_plans.json"


class PlanError(Exception):
    pass


def _chain_wait():
    s = _net_store()
    with s["lock"]:
        now = time.monotonic()
        wait = max(0.0, s.get("chain_next", 0.0) - now)
        s["chain_next"] = max(now, s.get("chain_next", 0.0)) + CHAIN_MIN_INTERVAL
    if wait > 0:
        time.sleep(wait)


def _dhan_post(path: str, body: dict, chain: bool = False) -> dict:
    """POST to a Dhan v2 endpoint with the shared token, one forced renewal on auth failure, and retries."""
    s = _net_store()
    renewed = False
    for k in range(3):
        _chain_wait() if chain else _wait_slot()
        s["calls"] += 1
        tok = get_token()
        if not tok:
            raise RuntimeError("No Dhan access token. " + (_token_store()["last_error"] or "Check the Dhan secrets."))
        cid = _cfg("DHAN_CLIENT_ID", "1100480354")
        headers = {"access-token": tok, "client-id": cid, "dhanClientId": cid, "Content-Type": "application/json"}
        try:
            r = requests.post(f"https://api.dhan.co/v2/{path}", headers=headers, json=body, timeout=25)
        except Exception as e:
            s["last_error"] = f"network: {str(e)[:120]}"
            time.sleep(min(2 ** k, 6))
            continue
        if r.status_code == 200:
            try:
                return r.json()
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
            time.sleep(min(3 * 2 ** k, 10))
            continue
        raise RuntimeError(f"Dhan {path} returned HTTP {r.status_code}: {txt[:160]}")
    raise RuntimeError(s["last_error"] or "Dhan did not respond.")


# ---- Black-Scholes helpers (vectorised, CE/PE naming) -----------------------
_erf_v = np.vectorize(math.erf)


def _ncdf_v(x):
    return 0.5 * (1.0 + _erf_v(np.asarray(x, dtype=float) / math.sqrt(2.0)))


def bs_vec(opt: str, S, K: float, T: float, iv: float, r: float = RATE) -> np.ndarray:
    S = np.asarray(S, dtype=float)
    if T <= 1e-7 or iv <= 0:
        return np.maximum(S - K, 0.0) if opt == "CE" else np.maximum(K - S, 0.0)
    sq = iv * math.sqrt(T)
    d1 = (np.log(S / K) + (r + iv * iv / 2.0) * T) / sq
    d2 = d1 - sq
    if opt == "CE":
        return S * _ncdf_v(d1) - K * math.exp(-r * T) * _ncdf_v(d2)
    return K * math.exp(-r * T) * _ncdf_v(-d2) - S * _ncdf_v(-d1)


def bs_greeks(opt: str, S: float, K: float, T: float, iv: float, r: float = RATE) -> dict:
    """delta, gamma, theta per day, vega per 1 vol point (per unit of underlying)."""
    if T <= 1e-7 or iv <= 0:
        itm = (S > K) if opt == "CE" else (S < K)
        d = (1.0 if opt == "CE" else -1.0) if itm else 0.0
        return dict(delta=d, gamma=0.0, theta=0.0, vega=0.0)
    sq = iv * math.sqrt(T)
    d1 = (math.log(S / K) + (r + iv * iv / 2.0) * T) / sq
    d2 = d1 - sq
    pdf = math.exp(-d1 * d1 / 2.0) / math.sqrt(2.0 * math.pi)
    N = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    if opt == "CE":
        delta = N(d1)
        th = -S * pdf * iv / (2 * math.sqrt(T)) - r * K * math.exp(-r * T) * N(d2)
    else:
        delta = N(d1) - 1.0
        th = -S * pdf * iv / (2 * math.sqrt(T)) + r * K * math.exp(-r * T) * N(-d2)
    return dict(delta=delta, gamma=pdf / (S * sq), theta=th / 365.0, vega=S * pdf * math.sqrt(T) / 100.0)


def _norm_iv(v) -> float:
    try:
        v = float(v or 0)
    except Exception:
        return 0.0
    return v / 100.0 if v > 3 else v     # Dhan reports IV in percent


def plan_ref_date() -> date:
    """Date used to pick 'Weekly 1' etc. After the 15:30 close an expiring contract is gone, so look from tomorrow."""
    n = now_ist()
    return n.date() if n.time() < dtime(15, 30) else n.date() + timedelta(days=1)


def _expiry_dt(d: date) -> datetime:
    return IST.localize(datetime(d.year, d.month, d.day, 15, 30))


# ---- data: expiries and chain ---------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def expiries_cached(source: str, symbol: str, day_key: str) -> List[date]:
    if source == "live":
        j = _dhan_post("optionchain/expirylist", {"UnderlyingScrip": SYMBOLS[symbol]["id"], "UnderlyingSeg": "IDX_I"})
        out = sorted({date.fromisoformat(str(x)[:10]) for x in (j.get("data") or [])})
        if not out:
            raise RuntimeError("Dhan returned no expiry list for this underlying.")
        return out
    today = date.fromisoformat(day_key)
    out = set(expiry_list("MONTH", today, 4, symbol))
    if SYMBOLS[symbol]["weekly"]:
        out |= set(expiry_list("WEEK", today, 6, symbol))
    return sorted(out)


def sim_chain(symbol: str, expiry: date) -> dict:
    cfg = SYMBOLS[symbol]
    wob = math.sin(time.time() / 90.0) * 0.0015 + ((zlib.crc32(symbol.encode()) % 100) - 50) / 50 * 0.002
    spot = round(cfg["base"] * (1 + wob), 2)
    T = max(0.0, (_expiry_dt(expiry) - now_ist()).total_seconds()) / (365 * 86400)
    atm = round(spot / cfg["step"]) * cfg["step"]
    opts = {}
    for i in range(-40, 41):
        K = int(atm + i * cfg["step"])
        for side in ("CE", "PE"):
            m = math.log(K / spot)
            iv = 0.135 + 0.6 * m * m + (-0.12 * m if side == "PE" else 0.0) + 0.02 * math.exp(-T * 20)
            px = float(bs_vec(side, np.array([spot]), K, T, iv)[0])
            if px < 0.05:
                continue
            h = zlib.crc32(f"{symbol}{K}{side}".encode())
            half = max(0.05, px * (0.004 + (h % 7) * 0.003))
            opts[(K, side)] = dict(ltp=round(px, 2), bid=round(max(px - half, 0.05), 2), ask=round(px + half, 2),
                                   iv=iv, oi=int(2000 + (h % 90000) * math.exp(-abs(i) / 14)), vol=int(h % 50000))
    return {"spot": spot, "opts": opts}


def dhan_chain(symbol: str, expiry: date) -> dict:
    j = _dhan_post("optionchain", {"UnderlyingScrip": SYMBOLS[symbol]["id"], "UnderlyingSeg": "IDX_I",
                                   "Expiry": expiry.isoformat()}, chain=True)
    d = j.get("data") or {}
    opts = {}
    for k, v in (d.get("oc") or {}).items():
        try:
            K = int(round(float(k)))
        except Exception:
            continue
        for side, key in (("CE", "ce"), ("PE", "pe")):
            o = v.get(key)
            if not o:
                continue
            opts[(K, side)] = dict(ltp=float(o.get("last_price") or 0), bid=float(o.get("top_bid_price") or 0),
                                   ask=float(o.get("top_ask_price") or 0), iv=_norm_iv(o.get("implied_volatility")),
                                   oi=int(o.get("oi") or 0), vol=int(o.get("volume") or 0),
                                   sid=str(o.get("security_id") or ""), raw=dict(o))
    spot = float(d.get("last_price") or 0)
    if not opts or spot <= 0:
        raise RuntimeError(f"Dhan returned an empty option chain for {symbol} {expiry:%d %b %Y}.")
    return {"spot": spot, "opts": opts}


@st.cache_data(ttl=20, show_spinner=False)
def chain_cached(source: str, symbol: str, expiry_iso: str, nonce: int) -> dict:
    exp = date.fromisoformat(expiry_iso)
    out = dhan_chain(symbol, exp) if source == "live" else sim_chain(symbol, exp)
    out["fetched"] = now_ist().strftime("%H:%M:%S")
    return out


# ---- building the plan ------------------------------------------------------
def _snap(d: date, listed: List[date]) -> date:
    if d in listed:
        return d
    near = min(listed, key=lambda x: abs((x - d).days))
    if abs((near - d).days) <= 3:
        return near
    raise PlanError(f"No listed expiry near {d:%d %b %Y}. Listed: " + ", ".join(f"{x:%d %b}" for x in listed[:6]))


def build_plan(source: str, symbol: str, lot: int, specs: List[dict], basis: str, nonce: int) -> dict:
    if not specs:
        raise PlanError("Switch on at least one leg (use the toggle at the top of each leg).")
    now = now_ist()
    today = plan_ref_date()
    listed = expiries_cached(source, symbol, today.isoformat())
    resolved = []
    for sp in specs:
        _, d = resolve_expiry(symbol, sp["exp"], sp.get("cdate"), today)
        resolved.append(_snap(d, listed))
    chains = {d: chain_cached(source, symbol, d.isoformat(), nonce) for d in sorted(set(resolved))}
    first = chains[min(chains)]
    spot = first["spot"]
    legs, notes = [], []
    for sp, d in zip(specs, resolved):
        ch, typ = chains[d], sp["type"]
        opts = ch["opts"]
        strikes = sorted({k for (k, t) in opts if t == typ and opts[(k, t)]["ltp"] + opts[(k, t)]["bid"] + opts[(k, t)]["ask"] > 0})
        if not strikes:
            raise PlanError(f"No live {typ} prices for the {d:%d %b} expiry.")
        mode, val = sp["mode"], float(sp["val"])
        atm = min(strikes, key=lambda k: abs(k - ch["spot"]))
        if mode == "ATM offset":
            i = strikes.index(atm) + int(val)
            if not 0 <= i < len(strikes):
                raise PlanError(f"ATM {int(val):+d} is outside the {d:%d %b} chain ({strikes[0]} to {strikes[-1]}).")
            K = strikes[i]
        elif mode == "Fixed strike":
            K = min(strikes, key=lambda k: abs(k - val))
            if K != int(val):
                notes.append(f"{int(val)} {typ} is not listed for {d:%d %b}; nearest listed strike {K} was used.")
        else:
            cand = [k for k in strikes if opts[(k, typ)]["ltp"] > 0]
            K = min(cand, key=lambda k: abs(opts[(k, typ)]["ltp"] - val))
        o = opts[(K, typ)]
        act = sp["act"]
        bid, ask, ltp = o["bid"], o["ask"], o["ltp"]
        pm = sp.get("pxm") or "Plan default"
        bas = basis if pm == "Plan default" else pm
        if bas == "Manual":
            px = float(sp.get("pxv") or 0)
            if px <= 0:
                raise PlanError(f"Enter a manual price above zero for {symbol} {K} {typ} {d:%d %b}.")
        elif bas == "Last":
            px = ltp
        elif bas == "Bid/Ask":
            px = (ask if act == "BUY" else bid) or ltp
        else:
            px = (bid + ask) / 2.0 if bid > 0 and ask > 0 else ltp
        if px <= 0:
            raise PlanError(f"No live price for {symbol} {K} {typ} {d:%d %b}.")
        mkt_basis = basis if pm in ("Plan default", "Manual") else pm
        mkt_px = ltp if mkt_basis == "Last" else ((ask if act == "BUY" else bid) or ltp) if mkt_basis == "Bid/Ask" else (
            (bid + ask) / 2.0 if bid > 0 and ask > 0 else ltp)
        T = max(0.0, (_expiry_dt(d) - now).total_seconds()) / (365 * 86400)
        iv = o["iv"]
        approx_iv = False
        if iv <= 0:
            iv, approx_iv = 0.15, True
        mid = (bid + ask) / 2.0 if bid > 0 and ask > 0 else 0.0
        legs.append(dict(lid=sp.get("lid"), act=act, typ=typ, K=K, expiry=d, lots=int(sp["lots"]), qty=int(sp["lots"]) * lot,
                         sign=1 if act == "BUY" else -1, px=float(px), bid=bid, ask=ask, ltp=ltp, iv=iv, T=T,
                         oi=o["oi"], vol=o["vol"], approx_iv=approx_iv, src=bas, mkt_px=float(mkt_px), sid=o.get("sid", ""),
                         spread=((ask - bid) / mid * 100.0) if mid > 0 else None,
                         name=f"{symbol} {K} {typ} {d:%d %b}"))
    # ATM IV of the earliest expiry, used for the probability estimate
    d0 = min(c["expiry"] for c in legs)
    ch0 = chains[d0]
    a0 = min({k for (k, _) in ch0["opts"]}, key=lambda k: abs(k - ch0["spot"]))
    ivs = [ch0["opts"][(a0, t)]["iv"] for t in ("CE", "PE") if (a0, t) in ch0["opts"] and ch0["opts"][(a0, t)]["iv"] > 0]
    return dict(symbol=symbol, spot=spot, legs=legs, notes=notes, fetched=first["fetched"], source=source,
                atm_iv=float(np.mean(ivs)) if ivs else 0.15, chains=chains, lot=lot, basis=basis,
                T_target=min(L["T"] for L in legs))


def plan_pnl(plan: dict, S, days_fwd: float = 0.0, iv_add: float = 0.0) -> np.ndarray:
    tot = np.zeros(len(S))
    for L in plan["legs"]:
        T = max(0.0, L["T"] - days_fwd / 365.0)
        v = bs_vec(L["typ"], S, L["K"], T, max(0.01, L["iv"] + iv_add))
        tot += L["sign"] * (v - L["px"]) * L["qty"]
    return tot


def plan_greeks(plan: dict, S: float, days_fwd: float = 0.0, iv_add: float = 0.0) -> dict:
    out = dict(delta=0.0, gamma=0.0, theta=0.0, vega=0.0)
    for L in plan["legs"]:
        T = max(0.0, L["T"] - days_fwd / 365.0)
        g = bs_greeks(L["typ"], S, L["K"], T, max(0.01, L["iv"] + iv_add))
        for k in out:
            out[k] += L["sign"] * L["qty"] * g[k]
    return out


def plan_stats(plan: dict) -> dict:
    s0 = plan["spot"]
    xs = np.linspace(s0 * 0.85, s0 * 1.15, 601)
    Tt = plan["T_target"]
    exp = plan_pnl(plan, xs, days_fwd=Tt * 365.0)
    sgn = np.sign(exp)
    be = [float(xs[i] - exp[i] * (xs[i + 1] - xs[i]) / (exp[i + 1] - exp[i]))
          for i in range(len(xs) - 1) if sgn[i] != sgn[i + 1] and exp[i + 1] != exp[i]]
    same_exp = len({L["expiry"] for L in plan["legs"]}) == 1
    up = sum(L["sign"] * L["qty"] for L in plan["legs"] if L["typ"] == "CE")
    unl_loss = same_exp and up < 0
    unl_profit = same_exp and up > 0
    # probability of profit at the first expiry, lognormal with the ATM IV and zero drift
    sig = max(plan["atm_iv"], 0.05)
    T = max(Tt, 1.0 / (365 * 24))
    mu = math.log(s0) - sig * sig * T / 2.0
    w = np.exp(-((np.log(xs) - mu) ** 2) / (2 * sig * sig * T)) / xs
    w = w / w.sum()
    net = sum(-L["sign"] * L["px"] * L["qty"] for L in plan["legs"])
    return dict(xs=xs, exp=exp, be=be, max_p=float(exp.max()), max_l=float(exp.min()), unl_loss=unl_loss,
                unl_profit=unl_profit, pop=float((w * (exp > 0)).sum()), ev=float((w * exp).sum()), net=net,
                same_exp=same_exp)


def plan_checks(plan: dict, st_: dict) -> List[Tuple[str, str]]:
    out = []
    for L in plan["legs"]:
        if L["spread"] is not None and L["spread"] > 5:
            out.append(("warn", f"{L['name']}: bid-ask spread is {L['spread']:.1f}% of mid, so fills may be worse than the plan."))
        if L["act"] == "SELL" and L["bid"] <= 0:
            out.append(("warn", f"{L['name']}: no bid on a short leg. You may not get a fill at this price."))
        if L["oi"] < 500:
            out.append(("warn", f"{L['name']}: open interest is only {L['oi']:,}. Liquidity is thin."))
        if L["src"] == "Manual":
            ref = (L["bid"] + L["ask"]) / 2.0 if L["bid"] > 0 and L["ask"] > 0 else L["ltp"]
            if ref > 0 and abs(L["px"] - ref) / ref > 0.10:
                out.append(("warn", f"{L['name']}: your manual price {L['px']:,.2f} is {abs(L['px'] - ref) / ref * 100:.0f}% away from the live price {ref:,.2f}."))
        if L["approx_iv"]:
            out.append(("info", f"{L['name']}: Dhan gave no IV, so 15% was assumed for the Greeks and scenarios."))
        if 0 < L["T"] * 365 < 1:
            out.append(("warn", f"{L['name']} expires in {L['T'] * 365 * 24:.1f} hours. Gamma risk is very high."))
    if st_["unl_loss"]:
        out.append(("bad", "Loss is unlimited on the upside because the position is net short calls."))
    if not st_["same_exp"]:
        out.append(("info", "Legs have different expiries. The at-expiry line is drawn at the first expiry and later legs are valued with Black-Scholes."))
    out += [("info", n) for n in plan["notes"]]
    return out


# ---- saved plans --------------------------------------------------------------
def _plans_remote_load() -> Optional[dict]:
    st_ = SharedToken()
    if not st_.enabled:
        return None
    try:
        r = requests.get(f"{st_.url}/storage/v1/object/authenticated/{st_.bucket}/{PLAN_PATH}", headers=st_._h(), timeout=15)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


def plans_load() -> dict:
    remote = _plans_remote_load()
    if remote is not None:
        return remote
    try:
        with open(PLAN_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def plans_save_all(plans: dict) -> str:
    body = json.dumps(plans, indent=1)
    where = "this server only (it may reset on redeploy, so also download the plan)"
    st_ = SharedToken()
    if st_.enabled:
        try:
            for attempt in range(2):
                r = requests.post(f"{st_.url}/storage/v1/object/{st_.bucket}/{PLAN_PATH}",
                                  headers=st_._h("application/json", upsert=True), data=body, timeout=15)
                if r.status_code in (200, 201):
                    where = "Supabase"
                    break
                if attempt == 0:
                    requests.post(f"{st_.url}/storage/v1/bucket", headers=st_._h("application/json"),
                                  json={"id": st_.bucket, "name": st_.bucket, "public": False}, timeout=15)
        except Exception:
            pass
    try:
        with open(PLAN_FILE, "w") as f:
            f.write(body)
    except Exception:
        if where != "Supabase":
            return "nowhere (the server could not write)"
    return where


def cb_load_plan():
    name = st.session_state.get("plan_pick")
    pl = st.session_state.get("_plans", {}).get(name)
    if not pl:
        return
    cb_clear()
    if pl["symbol"] in SYMBOLS:
        st.session_state["symbol"] = pl["symbol"]
        st.session_state["_fx_sym"] = pl["symbol"]
    for sp in pl["legs"]:
        lid = _new_leg(sp["act"], sp["type"], 1, sp["mode"], sp["val"], sp["lots"], exp=sp["exp"])
        st.session_state[f"pxm_l_{lid}"] = sp.get("pxm") if sp.get("pxm") in PX_AUTO else "Plan default"
        st.session_state[f"pxal_{lid}"] = sp.get("pxm") != "Manual"
        st.session_state[f"pxv_{lid}"] = float(sp.get("pxv") or 0.0)
        st.session_state[f"on_{lid}"] = bool(sp.get("on", True))
        if sp.get("cdate"):
            try:
                cd = date.fromisoformat(sp["cdate"])
                if cd >= now_ist().date():
                    st.session_state[f"cdate_{lid}"] = cd
            except Exception:
                pass
    st.session_state["plan_target"] = float(pl.get("target", 0))
    st.session_state["plan_stop"] = float(pl.get("stop", 0))
    st.session_state["plan_notes"] = pl.get("notes", "")
    st.session_state["plan_name"] = name
    st.session_state["_loaded"] = True


# ---- rendering ----------------------------------------------------------------
def plan_figure(plan: dict, stt: dict, scen: dict, target: float, stop: float) -> go.Figure:
    xs = stt["xs"]
    s0 = plan["spot"]
    sel = (xs >= s0 * 0.92) & (xs <= s0 * 1.08)
    xv = xs[sel]
    exp = stt["exp"][sel]
    t0 = plan_pnl(plan, xv, 0.0, 0.0)
    sc = plan_pnl(plan, xv, scen["days"], scen["iv"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xv, y=np.where(exp >= 0, exp, 0), mode="none", fill="tozeroy",
                             fillcolor="rgba(22,163,122,0.16)", hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=xv, y=np.where(exp < 0, exp, 0), mode="none", fill="tozeroy",
                             fillcolor="rgba(229,72,77,0.16)", hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=xv, y=exp, mode="lines", name="At expiry", line=dict(color="#5aa2ff", width=2.4),
                             hovertemplate="Spot %{x:,.0f}<br>₹%{y:,.0f}<extra>At expiry</extra>"))
    fig.add_trace(go.Scatter(x=xv, y=t0, mode="lines", name="Today (T+0)", line=dict(color="#a78bfa", width=1.8, dash="dash"),
                             hovertemplate="Spot %{x:,.0f}<br>₹%{y:,.0f}<extra>Today</extra>"))
    if scen["days"] or scen["iv"]:
        fig.add_trace(go.Scatter(x=xv, y=sc, mode="lines", name="Scenario", line=dict(color="#f2b84b", width=1.8, dash="dot"),
                                 hovertemplate="Spot %{x:,.0f}<br>₹%{y:,.0f}<extra>Scenario</extra>"))
    fig.add_hline(y=0, line_color="rgba(148,163,184,0.6)", line_width=1)
    if target > 0:
        fig.add_hline(y=target, line_color="#16a37a", line_dash="dot", annotation_text="Target", annotation_position="top left")
    if stop > 0:
        fig.add_hline(y=-stop, line_color="#e5484d", line_dash="dot", annotation_text="Stop", annotation_position="bottom left")
    fig.add_vline(x=s0, line_dash="dot", line_color="#f2b84b", annotation_text="Spot", annotation_position="top")
    if scen["move"]:
        fig.add_vline(x=s0 * (1 + scen["move"] / 100.0), line_dash="dot", line_color="#94a3b8",
                      annotation_text="Scenario spot", annotation_position="bottom")
    for b in stt["be"]:
        if xv[0] <= b <= xv[-1]:
            fig.add_trace(go.Scatter(x=[b], y=[0], mode="markers", marker=dict(size=8, color="#f2b84b"),
                                     showlegend=False, hovertemplate=f"Break-even {b:,.0f}<extra></extra>"))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.15)", zeroline=False, tickprefix="₹")
    fig.update_layout(height=420, margin=dict(l=8, r=8, t=24, b=8), legend=dict(orientation="h", y=1.08, x=0),
                      font=dict(family="IBM Plex Sans, sans-serif", size=12))
    return fig


def _kpi(k, v, cl="", s=""):
    return f'<div class="hx-kpi"><div class="k">{k}</div><div class="v {cl}">{v}</div><div class="s">{s}</div></div>'


def render_plan(plan: dict, stt: dict):
    ss = st.session_state
    chips = [f'<span class="hx-chip strong">{plan["symbol"]}</span>',
             f'<span class="hx-chip">Spot <b>{plan["spot"]:,.2f}</b></span>',
             f'<span class="hx-chip">Updated {plan["fetched"]} IST</span>',
             f'<span class="hx-chip">Entry price: {plan["basis"]}</span>',
             f'<span class="hx-chip {"live" if plan["source"] == "live" else "sim"}">'
             f'{"Dhan live data" if plan["source"] == "live" else "Simulated data"}</span>',
             '<span class="hx-chip">Plan only, no orders are sent</span>']
    st.markdown(f'<div class="hx-chips">{"".join(chips)}</div>', unsafe_allow_html=True)

    net = stt["net"]
    mp = "Unlimited" if stt["unl_profit"] else money(stt["max_p"], True)
    ml = "Unlimited" if stt["unl_loss"] else money(stt["max_l"])
    rr = "n/a"
    if not stt["unl_loss"] and not stt["unl_profit"] and stt["max_l"] < 0 and stt["max_p"] > 0:
        rr = f"1 : {stt['max_p'] / abs(stt['max_l']):.2f}"
    cards = "".join([
        _kpi("Max profit", mp, "pos", "At the first expiry, within ±15% of spot" if not stt["unl_profit"] else "Net long calls"),
        _kpi("Max loss", ml, "neg", "At the first expiry, within ±15% of spot" if not stt["unl_loss"] else "Net short calls"),
        _kpi("Prob. of profit", f"{stt['pop'] * 100:.0f}%", "", f"Lognormal, ATM IV {plan['atm_iv'] * 100:.1f}%"),
        _kpi("Risk to reward", rr, "", "Loss : profit"),
        _kpi("Break-even", ", ".join(f"{b:,.0f}" for b in stt["be"]) or "none", "", "Spot levels at expiry")])
    st.markdown(
        f'<div class="hx-hero"><div class="hx-main {"pos" if net >= 0 else "neg"}">'
        f'<div class="k">{"Net credit" if net >= 0 else "Net debit"}</div>'
        f'<div class="big {"pos" if net >= 0 else "neg"}">{money(abs(net))}</div>'
        f'<div class="spark">{sparkline(stt["exp"])}</div></div>'
        f'<div class="hx-kpis">{cards}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="hx-sec">Legs at live prices</div>', unsafe_allow_html=True)
    out = []
    for L in plan["legs"]:
        val = -L["sign"] * L["px"] * L["qty"]
        sp = f'{L["spread"]:.1f}%' if L["spread"] is not None else "n/a"
        out.append(
            f'<div class="hx-leg {L["act"].lower()}"><div class="top">{badge(L["act"])}<span class="nm">{esc(L["name"])}</span></div>'
            f'<div class="px"><span>{L["px"]:,.2f}</span><span class="arr">bid {L["bid"]:,.2f} / ask {L["ask"]:,.2f}</span>'
            f'<span class="qty">{L["lots"]} lot · {L["qty"]} qty · price: {L["src"].lower()} · IV {L["iv"] * 100:.1f}% · spread {sp} · OI {L["oi"]:,}</span></div>'
            f'<div class="pl {cls(val)}">{money(val, True)}</div>'
            f'<div class="hx-ev">{"Credit" if val >= 0 else "Debit"} at entry</div></div>')
    st.markdown(f'<div class="hx-legs">{"".join(out)}</div>', unsafe_allow_html=True)

    st.markdown('<div class="hx-sec">What if</div>', unsafe_allow_html=True)
    maxd = max(0.0, plan["T_target"] * 365.0)
    c1, c2, c3 = st.columns(3)
    munit = c1.radio("Spot move in", ["Percent", "Points"], horizontal=True, key="sc_unit")
    if munit == "Points":
        pts = c1.slider("Spot move (points)", -5000, 5000, 0, 25, key="sc_pts",
                        help="Index points above or below the current level, from -5000 to +5000.")
        move = pts / plan["spot"] * 100.0
        c1.caption(f"{move:+.2f}% from {plan['spot']:,.0f}, scenario spot {plan['spot'] + pts:,.0f}")
    else:
        move = c1.slider("Spot move (%)", -10.0, 10.0, 0.0, 0.25, key="sc_move")
        c1.caption(f"{plan['spot'] * move / 100.0:+,.0f} points from {plan['spot']:,.0f}")
    ivc = c2.slider("IV change (vol points)", -10.0, 10.0, 0.0, 0.5, key="sc_iv")
    days = c3.slider("Days passed", 0.0, float(max(round(maxd, 1), 0.1)), 0.0, 0.1, key="sc_days",
                     help="Time forward from now. At the maximum, the first expiry is reached.")
    scen = dict(move=move, iv=ivc / 100.0, days=days)
    S1 = plan["spot"] * (1 + move / 100.0)
    p_now = float(plan_pnl(plan, np.array([plan["spot"]]))[0])
    p_sc = float(plan_pnl(plan, np.array([S1]), days, scen["iv"])[0])
    g0 = plan_greeks(plan, plan["spot"])
    g1 = plan_greeks(plan, S1, days, scen["iv"])
    gk = [_kpi("Scenario P&L", money(p_sc, True), cls(p_sc), f"At spot {S1:,.0f}. Now: {money(p_now, True)}"),
          _kpi("Net delta", f"{g1['delta']:+,.1f}", "", f"Now {g0['delta']:+,.1f} (units of the index)"),
          _kpi("Net gamma", f"{g1['gamma']:+.4f}", "", f"Now {g0['gamma']:+.4f}"),
          _kpi("Theta per day", money(g1["theta"], True), cls(g1["theta"]), f"Now {money(g0['theta'], True)}"),
          _kpi("Vega per vol point", money(g1["vega"], True), cls(g1["vega"]), f"Now {money(g0['vega'], True)}")]
    st.markdown(f'<div class="hx-kpis" style="margin-bottom:12px">{"".join(gk)}</div>', unsafe_allow_html=True)

    t1, t2 = st.columns(2)
    target = t1.number_input("Target profit (₹, 0 for none)", min_value=0.0, step=1000.0, key="plan_target")
    stop = t2.number_input("Stop loss (₹, 0 for none)", min_value=0.0, step=1000.0, key="plan_stop")
    pchart(plan_figure(plan, stt, scen, target, stop))
    st.caption("Greeks are Black-Scholes values from the live IV of each strike, shown for the whole position "
               f"(theta and vega in rupees). Expiry curve is drawn at {min(L['expiry'] for L in plan['legs']):%d %b}.")

    checks = plan_checks(plan, stt)
    if checks:
        st.markdown('<div class="hx-sec">Risk checks</div>', unsafe_allow_html=True)
        for kind, msg in checks:
            (st.error if kind == "bad" else st.warning if kind == "warn" else st.info)(msg)

    render_margin(plan, stt)

    tc, tf, ts = st.tabs(["Option chain", "Legs table", "Save and load"])
    with tc:
        ch = plan["chains"][min(plan["chains"])]
        ks = sorted({k for (k, _) in ch["opts"]})
        a = min(ks, key=lambda k: abs(k - ch["spot"]))
        i = ks.index(a)
        held = {(L["K"], L["typ"]) for L in plan["legs"] if L["expiry"] == min(plan["chains"])}
        rows = []
        for k in ks[max(0, i - 8): i + 9]:
            ce, pe = ch["opts"].get((k, "CE")), ch["opts"].get((k, "PE"))
            f = lambda o, key, fmt: (fmt.format(o[key]) if o else "-")
            mark = " ◀" if k == a else ""
            rows.append([f(ce, "oi", "{:,}"), f"{ce['iv'] * 100:.1f}" if ce else "-",
                         ("<b>" if (k, "CE") in held else "") + f(ce, "ltp", "{:,.2f}") + ("</b>" if (k, "CE") in held else ""),
                         f"<b>{k}{mark}</b>",
                         ("<b>" if (k, "PE") in held else "") + f(pe, "ltp", "{:,.2f}") + ("</b>" if (k, "PE") in held else ""),
                         f"{pe['iv'] * 100:.1f}" if pe else "-", f(pe, "oi", "{:,}")])
        st.markdown(html_table(["CE OI", "CE IV %", "CE LTP", "Strike", "PE LTP", "PE IV %", "PE OI"], rows,
                               ["r", "r", "r", "r", "r", "r", "r"]), unsafe_allow_html=True)
        st.caption(f"Chain for the {min(plan['chains']):%d %b} expiry. Bold prices are your legs. ◀ marks ATM.")
    with tf:
        df = pd.DataFrame([{"Action": L["act"], "Contract": L["name"], "Lots": L["lots"], "Qty": L["qty"],
                            "Entry price": round(L["px"], 2), "Price basis": L["src"], "Bid": L["bid"], "Ask": L["ask"], "IV %": round(L["iv"] * 100, 2),
                            "OI": L["oi"], "Premium (₹)": round(-L["sign"] * L["px"] * L["qty"], 0)} for L in plan["legs"]])
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button("Download legs as CSV", df.to_csv(index=False).encode(), "plan_legs.csv", "text/csv")
    with ts:
        st.text_input("Plan name", key="plan_name", placeholder="e.g. Tuesday short strangle")
        st.text_area("Notes", key="plan_notes", height=80)
        record = dict(name=ss.get("plan_name", "").strip(), saved_at=now_ist().isoformat(timespec="seconds"),
                      symbol=plan["symbol"], lot=plan["lot"], basis=plan["basis"],
                      legs=[{**sp, "cdate": sp["cdate"].isoformat() if sp.get("cdate") else None} for sp in collect_specs(active_only=False)],
                      target=float(target), stop=float(stop), notes=ss.get("plan_notes", ""),
                      snapshot=dict(spot=plan["spot"], net=net, max_profit=stt["max_p"], max_loss=stt["max_l"],
                                    pop=stt["pop"], at=plan["fetched"]))
        if st.button("Save plan", disabled=not record["name"]):
            plans = plans_load()
            plans[record["name"]] = record
            where = plans_save_all(plans)
            st.success(f"Saved '{record['name']}' to {where}.")
        st.download_button("Download this plan (JSON)", json.dumps(record, indent=1).encode(),
                           f"plan_{record['name'] or 'untitled'}.json".replace(" ", "_"), "application/json")
        plans = plans_load()
        ss["_plans"] = plans
        if plans:
            st.selectbox("Saved plans", sorted(plans), key="plan_pick")
            pk = ss.get("plan_pick")
            if pk in plans:
                sn = plans[pk].get("snapshot", {})
                st.caption(f"Saved {plans[pk].get('saved_at', '')} at spot {sn.get('spot', 0):,.0f}, "
                           f"net {money(sn.get('net', 0), True)}, probability of profit {sn.get('pop', 0) * 100:.0f}%.")
            st.button("Load into the leg editor", on_click=cb_load_plan)
        else:
            st.caption("No saved plans yet.")


# ---- margin (Dhan margin calculator, F&O) ------------------------------------------------
SCRIP_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def scrip_options(symbol: str) -> pd.DataFrame:
    """Index option contracts for one underlying from Dhan's public scrip master (security ids)."""
    r = requests.get(SCRIP_URL, timeout=180)
    r.raise_for_status()
    want = {"SEM_EXM_EXCH_ID", "SEM_SMST_SECURITY_ID", "SEM_INSTRUMENT_NAME", "SEM_TRADING_SYMBOL",
            "SEM_EXPIRY_DATE", "SEM_STRIKE_PRICE", "SEM_OPTION_TYPE"}
    df = pd.read_csv(io.StringIO(r.text), usecols=lambda c: c.strip() in want, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df = df[(df["SEM_INSTRUMENT_NAME"].astype(str).str.strip() == "OPTIDX")
            & (df["SEM_TRADING_SYMBOL"].astype(str).str.upper().str.startswith(symbol + "-"))]
    out = pd.DataFrame({"expiry": pd.to_datetime(df["SEM_EXPIRY_DATE"], errors="coerce").dt.date,
                        "strike": pd.to_numeric(df["SEM_STRIKE_PRICE"], errors="coerce").round().astype("Int64"),
                        "typ": df["SEM_OPTION_TYPE"].astype(str).str.strip().str.upper(),
                        "sid": df["SEM_SMST_SECURITY_ID"].astype(str).str.strip()})
    return out.dropna(subset=["expiry", "strike"]).reset_index(drop=True)


def find_security_id(symbol: str, expiry: date, strike: int, typ: str) -> str:
    df = scrip_options(symbol)
    m = df[(df["expiry"] == expiry) & (df["strike"] == int(strike)) & (df["typ"] == typ)]
    return str(m.iloc[0]["sid"]) if len(m) else ""


def _parse_margin(j) -> dict:
    d = (j.get("data") if isinstance(j, dict) and isinstance(j.get("data"), dict) else j) or {}
    norm = {str(k).lower().replace("_", ""): v for k, v in d.items()} if isinstance(d, dict) else {}

    def pick(*keys):
        for k in keys:
            if k in norm:
                try:
                    return float(norm[k])
                except Exception:
                    pass
        return None
    return dict(total=pick("totalmargin"), span=pick("spanmargin", "span"), exposure=pick("exposuremargin", "exposure"),
                hedge=pick("hedgebenefit"), available=pick("availablebalance", "availablebal"),
                short=pick("insufficientbalance", "insufficientbal"), brokerage=pick("brokerage"))


def dhan_margin(plan: dict, product: str) -> dict:
    cid = _cfg("DHAN_CLIENT_ID", "1100480354")
    seg = SYMBOLS[plan["symbol"]]["seg"]
    scrips = []
    for L in plan["legs"]:
        sid = L.get("sid") or find_security_id(plan["symbol"], L["expiry"], L["K"], L["typ"])
        if not sid:
            raise RuntimeError(f"No Dhan security id found for {L['name']}, so margin cannot be checked.")
        scrips.append({"exchangeSegment": seg, "transactionType": L["act"], "quantity": int(L["qty"]),
                       "productType": product, "securityId": str(sid), "price": round(float(L["px"]), 2),
                       "triggerPrice": 0})
    multi_err = ""
    try:
        j = _dhan_post("margincalculator/multi", {"dhanClientId": cid, "includePosition": False,
                                                  "includeOrders": False, "scripList": scrips})
        res = _parse_margin(j)
        if res["total"] is not None:
            return dict(res, mode="strategy", raw=j, note="")
        multi_err = "the multi-leg response had no total margin"
    except RuntimeError as e:
        multi_err = str(e)[:160]
    # fallback: one call per leg, summed (no hedge benefit between legs)
    raws, tot = [], dict(total=0.0, span=0.0, exposure=0.0, brokerage=0.0)
    last = {}
    for sc in scrips:
        j = _dhan_post("margincalculator", {"dhanClientId": cid, **sc})
        raws.append(j)
        r1 = _parse_margin(j)
        if r1["total"] is None:
            raise RuntimeError("Dhan margin response had no total margin. See the raw response below.")
        for k in tot:
            tot[k] += r1[k] or 0.0
        last = r1
    return dict(tot, hedge=None, available=last.get("available"), short=None, mode="per-leg sum", raw=raws,
                note=f"Multi-leg margin was not available ({multi_err}). This is the sum of single-leg margins, "
                     "so it ignores the hedge benefit between legs and is usually higher.")


def render_margin(plan: dict, stt: dict):
    ss = st.session_state
    st.markdown('<div class="hx-sec">Margin (Dhan)</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 2])
    prod_label = c1.radio("Product", ["Positional", "Intraday"], horizontal=True, key="mg_prod")
    product = "MARGIN" if prod_label == "Positional" else "INTRADAY"
    sig = (plan["symbol"], prod_label, tuple((L["K"], L["typ"], L["act"], L["qty"], str(L["expiry"])) for L in plan["legs"]))
    live = plan["source"] == "live"
    if c2.button("Check margin with Dhan", disabled=not live,
                 help="Asks Dhan's margin calculator for this exact set of legs. Run it only when you need it."):
        try:
            with st.spinner("Asking Dhan for the margin"):
                ss["_margin"] = dict(sig=sig, res=dhan_margin(plan, product))
        except Exception as e:
            ss["_margin"] = None
            st.error(f"Margin check failed: {e}")
    if not live:
        st.caption("Margin needs live Dhan data. It is not available with simulated prices.")
        return
    m = ss.get("_margin")
    if not m:
        st.caption("Press the button to see SPAN, exposure and the total margin for these legs.")
        return
    r = m["res"]
    if m["sig"] != sig:
        st.caption("The legs or product changed since this check. Press the button again to refresh.")
    if r["short"] is None and r["available"] is not None and r["total"] is not None:
        r = dict(r, short=max(0.0, r["total"] - r["available"]))
    f = lambda v: money(v) if v is not None else "n/a"
    cards = [_kpi("Total margin", f(r["total"]), "", f"Method: {r['mode']}"),
             _kpi("SPAN", f(r["span"]), "", "Exchange risk margin"),
             _kpi("Exposure", f(r["exposure"]), "", "Exposure margin"),
             _kpi("Hedge benefit", f(r["hedge"]), "pos" if r["hedge"] else "", "Margin saved by hedged legs"),
             _kpi("Available balance", f(r["available"]), "", "In your Dhan account"),
             _kpi("Shortfall", f(r["short"]), "neg" if r["short"] else "", "Zero means enough funds")]
    if r["total"] and not stt["unl_profit"] and stt["max_p"] > 0:
        cards.append(_kpi("Return on margin", f"{stt['max_p'] / r['total'] * 100:.1f}%", "", "Max profit over total margin"))
    st.markdown(f'<div class="hx-kpis">{"".join(cards)}</div>', unsafe_allow_html=True)
    if r["note"]:
        st.warning(r["note"])
    with st.expander("Raw Dhan response"):
        st.json(r["raw"])


def planner_body(source: str, symbol: str, lot: int, basis: str):
    ss = st.session_state
    if ss.pop("_loaded", False):
        st.rerun()                      # a saved plan changed the leg editor in the sidebar
    try:
        plan = build_plan(source, symbol, lot, collect_specs(), basis, ss.get("chain_nonce", 0))
    except PlanError as e:
        st.warning(str(e))
        return
    except RuntimeError as e:
        st.error(f"{e} Nothing was cached for the failed request, so you can refresh.")
        return
    prev = ss.get("auto_px_live", {})
    cur = {L["lid"]: (L["K"], L["px"]) for L in plan["legs"] if L.get("lid") is not None}
    # price of an Auto leg is what the plan used; a manual leg keeps showing the market side so Auto can be re-ticked
    for L in plan["legs"]:
        if L.get("lid") is not None and L["src"] == "Manual":
            cur[L["lid"]] = (L["K"], L["mkt_px"])
    ss["auto_px_live"] = cur
    render_plan(plan, plan_stats(plan))
    if any(lid not in prev or prev[lid][0] != v[0] for lid, v in cur.items()):
        st.rerun(scope="app")           # refresh the price boxes in the leg editor


@st.fragment
def planner_static(source, symbol, lot, basis):
    planner_body(source, symbol, lot, basis)


@st.fragment(run_every=30)
def planner_30(source, symbol, lot, basis):
    planner_body(source, symbol, lot, basis)


@st.fragment(run_every=60)
def planner_60(source, symbol, lot, basis):
    planner_body(source, symbol, lot, basis)


def cb_refresh():
    st.session_state["chain_nonce"] = st.session_state.get("chain_nonce", 0) + 1


# ============================================================================
# STRATEGY FINDER
# ============================================================================
FINDER_TYPES = ["Long Call", "Short Call", "Long Put", "Short Put", "Bull Call Spread", "Bear Call Spread", "Bull Put Spread",
                "Bear Put Spread", "Long Straddle", "Short Straddle", "Long Strangle", "Short Strangle", "Iron Condor", "Jade Lizard"]
FINDER_MAX = 60000


def _leg_px(o: dict, act: str, basis: str) -> float:
    bid, ask, ltp = o["bid"], o["ask"], o["ltp"]
    if basis == "Last":
        return ltp or (bid + ask) / 2.0
    if basis == "Best":                      # passive limit price: buy at the bid, sell at the ask
        return (bid if act == "BUY" else ask) or ltp
    if basis == "Bid/Ask":
        return (ask if act == "BUY" else bid) or ltp
    return (bid + ask) / 2.0 if bid > 0 and ask > 0 else ltp


def finder_gex(opts: dict, gk: dict, S0: float, lot: int) -> dict:
    """GEX by strike from the chain's own open interest and IV (HedGEX formula, calls positive, puts negative)."""
    ks = sorted({k for (k, _) in opts})
    cg = np.array([opts[(k, "CE")]["oi"] * gk[(k, "CE")]["gamma"] if (k, "CE") in opts else 0.0 for k in ks]) * S0 ** 2 * lot / 1e9
    pg = -np.array([opts[(k, "PE")]["oi"] * gk[(k, "PE")]["gamma"] if (k, "PE") in opts else 0.0 for k in ks]) * S0 ** 2 * lot / 1e9
    net = cg + pg
    flip = None
    for i in range(len(ks) - 1):
        if net[i] * net[i + 1] < 0:
            f = ks[i] + (ks[i + 1] - ks[i]) * abs(net[i]) / (abs(net[i]) + abs(net[i + 1]))
            if flip is None or abs(f - S0) < abs(flip - S0):
                flip = float(f)
    return dict(call_wall=float(ks[int(np.argmax(cg))]) if len(ks) else None, put_wall=float(ks[int(np.argmin(pg))]) if len(ks) else None,
                flip=flip, net=float(net.sum()), ks=ks, net_by_strike=net)


def ltp_check(o: dict) -> str:
    """Flags a last traded price that disagrees with the live quote."""
    b, a, l = o["bid"], o["ask"], o["ltp"]
    if l <= 0:
        return "No LTP"
    if b <= 0 or a <= 0:
        return "No quote"
    tol = max(0.5, 0.02 * (a + b) / 2.0)
    if l < b - tol or l > a + tol:
        return "Stale LTP"
    return "OK"


def k_intr(S: float, K: float, typ: str) -> float:
    return max(S - K, 0.0) if typ == "CE" else max(K - S, 0.0)


OUTLOOK = {"Long Call": "Bullish", "Short Put": "Bullish", "Bull Call Spread": "Bullish", "Bull Put Spread": "Bullish", "Jade Lizard": "Bullish",
           "Long Put": "Bearish", "Short Call": "Bearish", "Bear Call Spread": "Bearish", "Bear Put Spread": "Bearish",
           "Long Straddle": "Big move", "Long Strangle": "Big move", "Short Straddle": "Range-bound", "Short Strangle": "Range-bound",
           "Iron Condor": "Range-bound"}


def finder_enumerate(ce: List[int], pe: List[int], atm: int, types: List[str], maxw: int, symmetric: bool) -> list:
    """Candidate strategies as (type name, [(action, CE/PE, strike), ...]) from the listed strikes."""
    out = []
    ice = {k: i for i, k in enumerate(ce)}
    ipe = {k: i for i, k in enumerate(pe)}
    both = sorted(set(ce) & set(pe))
    ia = min(range(len(both)), key=lambda i: abs(both[i] - atm)) if both else 0
    T = set(types)
    for k in ce:
        if "Long Call" in T: out.append(("Long Call", [("BUY", "CE", k)]))
        if "Short Call" in T: out.append(("Short Call", [("SELL", "CE", k)]))
    for k in pe:
        if "Long Put" in T: out.append(("Long Put", [("BUY", "PE", k)]))
        if "Short Put" in T: out.append(("Short Put", [("SELL", "PE", k)]))
    for a, k1 in enumerate(ce):
        for k2 in ce[a + 1:a + 1 + maxw]:
            if "Bull Call Spread" in T: out.append(("Bull Call Spread", [("BUY", "CE", k1), ("SELL", "CE", k2)]))
            if "Bear Call Spread" in T: out.append(("Bear Call Spread", [("SELL", "CE", k1), ("BUY", "CE", k2)]))
    for a, k1 in enumerate(pe):
        for k2 in pe[a + 1:a + 1 + maxw]:
            if "Bull Put Spread" in T: out.append(("Bull Put Spread", [("BUY", "PE", k1), ("SELL", "PE", k2)]))
            if "Bear Put Spread" in T: out.append(("Bear Put Spread", [("SELL", "PE", k1), ("BUY", "PE", k2)]))
    for k in both:
        if "Long Straddle" in T: out.append(("Long Straddle", [("BUY", "CE", k), ("BUY", "PE", k)]))
        if "Short Straddle" in T: out.append(("Short Straddle", [("SELL", "CE", k), ("SELL", "PE", k)]))
    if "Long Strangle" in T or "Short Strangle" in T:
        for i, kp in enumerate(both):
            for j in range(i + 1, min(len(both), i + 1 + 2 * maxw)):
                kc = both[j]
                if not (kp <= atm <= kc):
                    continue
                if symmetric and (ia - i) != (j - ia):
                    continue
                if "Long Strangle" in T: out.append(("Long Strangle", [("BUY", "PE", kp), ("BUY", "CE", kc)]))
                if "Short Strangle" in T: out.append(("Short Strangle", [("SELL", "PE", kp), ("SELL", "CE", kc)]))
    puts_otm = [k for k in pe if k <= atm]
    calls_otm = [k for k in ce if k >= atm]
    if "Iron Condor" in T:
        for kps in puts_otm:
            ip = ipe[kps]
            for kpl in pe[max(0, ip - maxw):ip]:
                for kcs in calls_otm:
                    ic = ice[kcs]
                    for kcl in ce[ic + 1:ic + 1 + maxw]:
                        if symmetric and not (ia - both.index(kps) == (both.index(kcs) - ia if kcs in both and kps in both else -1)
                                              and (ip - ipe[kpl]) == (ice[kcl] - ic)):
                            continue
                        out.append(("Iron Condor", [("BUY", "PE", kpl), ("SELL", "PE", kps), ("SELL", "CE", kcs), ("BUY", "CE", kcl)]))
                        if len(out) > FINDER_MAX:
                            return out
    if "Jade Lizard" in T:
        for kp in puts_otm:
            for kc1 in calls_otm:
                ic = ice[kc1]
                for kc2 in ce[ic + 1:ic + 1 + maxw]:
                    out.append(("Jade Lizard", [("SELL", "PE", kp), ("SELL", "CE", kc1), ("BUY", "CE", kc2)]))
    return out


def run_finder(source: str, symbol: str, lot: int, p: dict) -> dict:
    today = plan_ref_date()
    listed = [d for d in expiries_cached(source, symbol, today.isoformat()) if p["d0"] <= d <= p["d1"]][:p["max_exp"]]
    if not listed:
        raise PlanError("No listed expiry falls inside that date window. Widen the window.")
    rows, legs_store, capped = [], [], False
    now = now_ist()
    for d in listed:
        ch = chain_cached(source, symbol, d.isoformat(), p["nonce"])
        S0, opts = ch["spot"], ch["opts"]
        step = SYMBOLS[symbol]["step"]
        atm = int(round(S0 / step) * step)
        ok = lambda k, t: ((k, t) in opts and opts[(k, t)]["oi"] >= p["min_oi"] and opts[(k, t)]["vol"] >= p["min_vol"]
                           and opts[(k, t)]["ltp"] + opts[(k, t)]["bid"] + opts[(k, t)]["ask"] > 0)
        allk = sorted({k for (k, _) in opts})
        near = sorted(allk, key=lambda k: abs(k - atm))[: 2 * p["nstrikes"] + 1]
        win = set(near)
        ce = sorted(k for k in win if ok(k, "CE"))
        pe = sorted(k for k in win if ok(k, "PE"))
        cands = finder_enumerate(ce, pe, atm, p["types"], p["maxw"], p["sym"])
        if len(cands) > FINDER_MAX:
            capped, cands = True, cands[:FINDER_MAX]
        xs = np.linspace(S0 * 0.80, S0 * 1.20, 401)
        intr = {(k, t): (np.maximum(xs - k, 0.0) if t == "CE" else np.maximum(k - xs, 0.0)) for (k, t) in opts}
        T = max(0.0, (_expiry_dt(d) - now).total_seconds()) / (365 * 86400)
        gk = {}
        for (k, t), o in opts.items():
            gg = bs_greeks(t, S0, k, T, o["iv"] if o["iv"] > 0 else 0.15)
            gk[(k, t)] = gg
        gex = finder_gex(opts, gk, S0, lot)
        ivs = [opts[(atm, t)]["iv"] for t in ("CE", "PE") if (atm, t) in opts and opts[(atm, t)]["iv"] > 0]
        sig = max(float(np.mean(ivs)) if ivs else 0.15, 0.05)
        Te = max(T, 1.0 / (365 * 24))
        mu = math.log(S0) - sig * sig * Te / 2.0
        w = np.exp(-((np.log(xs) - mu) ** 2) / (2 * sig * sig * Te)) / xs
        w = w / w.sum()
        if p["unit"] == "Points":
            lo, hi = S0 + p["view"][0], S0 + p["view"][1]
        else:
            lo, hi = S0 * (1 + p["view"][0] / 100.0), S0 * (1 + p["view"][1] / 100.0)
        vm = (xs >= lo) & (xs <= hi)
        gf = p["gf"]
        if gf["regime"] == "Positive GEX" and gex["net"] <= 0 or gf["regime"] == "Negative GEX" and gex["net"] >= 0:
            continue
        if gf["flip"] == "Spot above flip" and not (gex["flip"] and S0 > gex["flip"]) or gf["flip"] == "Spot below flip" and not (gex["flip"] and S0 < gex["flip"]):
            continue
        qty = lot * p["lots"]
        for name, legs in cands:
            pay = np.zeros(401)
            net = 0.0
            net_ltp = net_best = 0.0
            chk = "OK"
            width = 0.0
            midsum = 0.0
            valid = True
            for act, typ, k in legs:
                o = opts[(k, typ)]
                px = _leg_px(o, act, p["basis"])
                floor = max(k_intr(S0, k, typ), 0.0)
                if px <= 0 or px < floor - max(1.0, 0.01 * floor):     # priced below intrinsic value: stale or crossed quote
                    valid = False
                    break
                sg = 1 if act == "BUY" else -1
                pay += sg * (intr[(k, typ)] - px)
                net += -sg * px
                c1 = ltp_check(o)
                if c1 != "OK" and chk == "OK":
                    chk = c1
                net_ltp += -sg * _leg_px(o, act, "Last")
                net_best += -sg * _leg_px(o, act, "Best")
                if o["bid"] > 0 and o["ask"] > 0:
                    width += o["ask"] - o["bid"]
                midsum += (o["bid"] + o["ask"]) / 2.0 if o["bid"] > 0 and o["ask"] > 0 else o["ltp"]
            if not valid:
                continue
            dl = th = vg = gm = 0.0
            for act, typ, k in legs:
                gg = gk[(k, typ)]
                sg = 1 if act == "BUY" else -1
                dl += sg * gg["delta"]
                th += sg * gg["theta"] * qty
                vg += sg * gg["vega"] * qty
                gm += sg * gg["gamma"]
            if not (gf["dmin"] <= dl <= gf["dmax"]):
                continue
            if (gf["theta"] == "Earns (positive)" and th <= 0) or (gf["theta"] == "Pays (negative)" and th >= 0):
                continue
            if (gf["vega"] == "Long vega" and vg <= 0) or (gf["vega"] == "Short vega" and vg >= 0):
                continue
            if (gf["gamma"] == "Long gamma" and gm <= 0) or (gf["gamma"] == "Short gamma" and gm >= 0):
                continue
            if gf["sold_calls"] and gex["call_wall"] and any(a == "SELL" and t == "CE" and k < gex["call_wall"] for a, t, k in legs):
                continue
            if gf["sold_puts"] and gex["put_wall"] and any(a == "SELL" and t == "PE" and k > gex["put_wall"] for a, t, k in legs):
                continue
            spr = width / midsum * 100.0 if midsum > 0 else 0.0
            if spr > p["max_spread"]:
                continue
            pay = pay * qty
            mp, ml = float(pay.max()), float(pay.min())
            if mp <= 0 or ml >= 0:      # no loss anywhere means the quotes are inconsistent, not a free trade
                continue
            winv = float((pay[vm] > 0).mean() * 100.0) if vm.any() else 0.0
            if winv < p["min_win"] - 1e-9:
                continue
            pop = float((w * (pay > 0)).sum()) * 100.0
            if pop < p["min_pop"]:
                continue
            sgn = np.sign(pay)
            be = [float(xs[i] - pay[i] * (xs[i + 1] - xs[i]) / (pay[i + 1] - pay[i])) for i in range(400)
                  if sgn[i] != sgn[i + 1] and pay[i + 1] != pay[i]]
            if gf["be_inside"] and gex["put_wall"] and gex["call_wall"] and not (be and all(min(gex["put_wall"], gex["call_wall"]) <= b <= max(gex["put_wall"], gex["call_wall"]) for b in be)):
                continue
            up = sum((1 if a == "BUY" else -1) for a, t, k in legs if t == "CE")
            rr = mp / abs(ml)
            rows.append(dict(Expiry=f"{d:%d %b} ({(d - today).days}d)", Days=(d - today).days, Strategy=name, Outlook=OUTLOOK[name],
                             Legs="   ".join(f"{'Buy' if a == 'BUY' else 'Sell'} {k} {t}" for a, t, k in legs),
                             **{"Max profit": mp, "Max loss": ml, "Reward/Risk": rr,
                                "Break-even": ", ".join(f"{b:,.0f}" for b in be[:3]),
                                "Net premium": net * qty, "Net @ LTP": net_ltp * qty, "Net @ Best": net_best * qty, "Spread %": spr,
                                "Avg payoff in view": float(pay[vm].mean()) if vm.any() else 0.0,
                                "Win % in view": float((pay[vm] > 0).mean() * 100.0) if vm.any() else 0.0,
                                "Delta (lots)": dl, "Theta/day": th, "Vega/pt": vg, "LTP check": chk,
                                "Walls": f"P {gex['put_wall']:,.0f} | C {gex['call_wall']:,.0f}", "GEX": "Positive" if gex["net"] > 0 else "Negative",
                                "POP %": pop, "Risk": "Undefined" if up < 0 else "Defined"}))
            legs_store.append(dict(legs=legs, expiry=d, T=T, spot=S0, opts=opts, xs=xs, w=w, gex=gex, view_lo=lo, view_hi=hi))
    if not rows:
        raise PlanError("No strategy passed the filters. Relax the volume, spread, probability, Greeks or GEX filters.")
    df = pd.DataFrame(rows)
    df["_i"] = np.arange(len(df))
    return dict(df=df, store=legs_store, capped=capped, view=p["view"], spot=float(legs_store[0]["spot"]), fetched=now_ist().strftime("%H:%M:%S"),
                qty=lot * p["lots"], expiries=listed)


def _finder_greeks(item: dict, qty: int) -> tuple:
    dl = th = 0.0
    for act, typ, k in item["legs"]:
        iv = item["opts"][(k, typ)]["iv"] or 0.15
        g = bs_greeks(typ, item["spot"], k, item["T"], iv)
        sg = 1 if act == "BUY" else -1
        dl += sg * g["delta"] * qty
        th += sg * g["theta"] * qty
    return dl, th


def cb_finder_open(idx: int):
    F = st.session_state.get("finder")
    if not F:
        return
    item = F["store"][idx]
    cb_clear()
    for act, typ, k in item["legs"]:
        lid = _new_leg(act, typ, 1, "Fixed strike", k, st.session_state.get("fnd_lots", 1), exp="Custom date")
        st.session_state[f"cdate_{lid}"] = item["expiry"]
    st.session_state["app_mode"] = "Plan live"


def render_finder(source: str, symbol: str, lot: int, basis: str):
    ss = st.session_state
    today = plan_ref_date()
    st.markdown('<div class="hx-sec">Search</div>', unsafe_allow_html=True)
    r1 = st.columns([1.3, 1, 1, 1])
    win = r1[0].date_input("Expiry window", value=(today, today + timedelta(days=14)), min_value=today, key="fnd_win")
    d0, d1 = (win[0], win[1]) if isinstance(win, (tuple, list)) and len(win) == 2 else (today, today + timedelta(days=14))
    unit = r1[1].radio("Expected move in", ["Percent", "Points"], horizontal=True, key="fnd_unit")
    base = SYMBOLS[symbol]["base"]
    stp = float(SYMBOLS[symbol]["step"])
    if unit == "Points":
        view = r1[1].slider("Expected spot move (points)", -5000, 5000, (250, 750), step=25, key=f"fnd_view_pts2_{symbol}",
                            help="Where you expect the index to be at expiry, as points above or below the current level, from -5000 to +5000. "
                                 "'Avg payoff in view' and 'Win % in view' are measured inside this band.")
        view = (float(view[0]), float(view[1]))
        F0 = ss.get("finder")
        ref = F0["spot"] if F0 else base
        r1[1].caption(f"About {view[0] / ref * 100:+.1f}% to {view[1] / ref * 100:+.1f}% from {ref:,.0f}")
    else:
        view = r1[1].slider("Expected spot move (%)", -20.0, 20.0, (5.0, 10.0), step=0.5, key="fnd_view",
                            help="Where you expect the index to be at expiry, as a percent move from now. 'Avg payoff in view' and "
                                 "'Win % in view' are measured inside this band.")
        F0 = ss.get("finder")
        ref = F0["spot"] if F0 else base
        r1[1].caption(f"About {ref * view[0] / 100:+,.0f} to {ref * view[1] / 100:+,.0f} points from {ref:,.0f}")
    lots = r1[2].number_input("Lots", min_value=1, step=1, value=1, key="fnd_lots")
    max_exp = r1[3].number_input("Max expiries", min_value=1, max_value=6, value=3, step=1, key="fnd_maxexp",
                                 help="Each expiry is one Dhan option chain call, about 3 seconds apart on live data.")
    types = st.multiselect("Strategy types", FINDER_TYPES, default=FINDER_TYPES, key="fnd_types")
    r2 = st.columns(5)
    maxw = int(r2[0].number_input("Max spread width (strikes apart)", min_value=1, max_value=30, value=8, step=1, key="fnd_w"))
    nstr = int(r2[1].number_input("Strikes each side of ATM", min_value=3, max_value=40, value=15, step=1, key="fnd_ns"))
    min_oi = int(r2[2].number_input("Min open interest per leg", min_value=0, value=1000, step=500, key="fnd_oi"))
    min_vol = int(r2[3].number_input("Min volume per leg", min_value=0, value=0, step=100, key="fnd_vol"))
    max_sp = float(r2[4].number_input("Max bid-ask spread %", min_value=0.0, value=15.0, step=1.0, key="fnd_sp",
                                      help="Sum of the legs' bid-ask gaps as a percent of the legs' combined premium."))
    r3 = st.columns([1, 1, 0.8, 1, 0.8])
    min_pop = float(r3[0].number_input("Min probability of profit %", min_value=0.0, max_value=100.0, value=15.0, step=5.0, key="fnd_pop",
                                       help="Lognormal estimate from ATM IV at the expiry. Filters out cheap far strikes that almost never pay."))
    min_win = float(r3[1].slider("Profit coverage of view band %", 0, 100, 100, step=5, key="fnd_win_pct",
                                 help="Keeps only strategies that are profitable across at least this share of your expected-move band. "
                                      "100 means profit everywhere inside the band, so the output matches your view limits exactly. Lower it to see near misses."))
    sym = r3[2].checkbox("Symmetric strikes", value=False, key="fnd_sym", help="Strangles and condors with equal distance from ATM on both sides.")
    sort_by = r3[3].selectbox("Sort by", ["Reward/Risk", "Avg payoff in view", "Win % in view", "POP %", "Max profit", "Theta/day", "Delta (lots)"], key="fnd_sort")
    with st.expander("Greeks and GEX filters"):
        g1 = st.columns(4)
        dr = g1[0].slider("Net delta per lot of strategy", -4.0, 4.0, (-4.0, 4.0), step=0.1, key="fnd_dl",
                          help="Net delta divided by lot size. +1 behaves like one long index lot, -1 like one short lot.")
        th_f = g1[1].selectbox("Theta", ["Any", "Earns (positive)", "Pays (negative)"], key="fnd_th",
                               help="Earns means the position gains from time decay each day, which is typical of sold options.")
        vg_f = g1[2].selectbox("Vega", ["Any", "Long vega", "Short vega"], key="fnd_vg", help="Long vega gains if implied vol rises.")
        gm_f = g1[3].selectbox("Gamma", ["Any", "Long gamma", "Short gamma"], key="fnd_gm", help="Long gamma gains from large moves.")
        g2 = st.columns(4)
        rg_f = g2[0].selectbox("Market GEX regime", ["Any", "Positive GEX", "Negative GEX"], key="fnd_rg",
                               help="Net GEX of the expiry's chain. Positive tends to pin spot, negative tends to let moves run.")
        fl_f = g2[1].selectbox("Spot versus gamma flip", ["Any", "Spot above flip", "Spot below flip"], key="fnd_fl")
        sc_f = g2[2].checkbox("Sold calls at or above the call wall", key="fnd_sc")
        sp_f = g2[3].checkbox("Sold puts at or below the put wall", key="fnd_sp2")
        be_f = st.checkbox("Break-evens between the put wall and the call wall", key="fnd_be",
                           help="Keeps only strategies whose profit zone sits inside the GEX walls.")
        st.caption("GEX is worked out from the open interest and IV in the same option chain, so these filters cost no extra Dhan calls. "
                   "Calls count positive and puts negative. The call wall is the strike with the most call GEX and the put wall the strike with the most put GEX.")
    run_btn = r3[4].button("Find strategies", type="primary", width="stretch", key="fnd_go")
    st.caption(f"Pricing uses the '{basis}' setting in the sidebar. Max profit, max loss and break-evens come from the expiry payoff over "
               "spot ±20% for the quantity above. 'Undefined' risk means a net short call exposure, so the loss is not capped.")
    if run_btn:
        if not types:
            st.warning("Choose at least one strategy type.")
            return
        try:
            with st.spinner("Reading option chains and building strategies"):
                ss["finder"] = run_finder(source, symbol, lot, dict(d0=d0, d1=d1, view=view, lots=int(lots), max_exp=int(max_exp), types=types,
                                                                     maxw=maxw, nstrikes=nstr, min_oi=min_oi, min_vol=min_vol, max_spread=max_sp,
                                                                     min_pop=min_pop, min_win=min_win, sym=sym, basis=basis, nonce=ss.get("chain_nonce", 0), unit=unit,
                                                                     gf=dict(dmin=dr[0], dmax=dr[1], theta=th_f, vega=vg_f, gamma=gm_f, regime=rg_f, flip=fl_f,
                                                                             sold_calls=sc_f, sold_puts=sp_f, be_inside=be_f)))
        except PlanError as e:
            ss["finder"] = None
            st.warning(str(e))
            return
        except RuntimeError as e:
            ss["finder"] = None
            st.error(str(e))
            return
    F = ss.get("finder")
    if not F:
        st.info("Set your view and filters, then press 'Find strategies'.")
        return
    m1, m2 = st.columns([2, 1])
    pick = m1.radio("Show", ["Top N overall", "Top N for each market view", "Top N for each strategy type"], horizontal=True, key="fnd_show",
                    help="Market view groups strategies by outlook: Bullish, Bearish, Range-bound and Big move.")
    topn = int(m2.number_input("N", min_value=1, max_value=400, value=100, step=5, key="fnd_n"))
    per_unit = st.radio("Premium columns show", ["Total ₹", "Per unit (index points)"], horizontal=True, key="fnd_pu",
                        help=f"Total multiplies by the quantity ({F['qty']} units). Per unit matches the price you see on a broker screen.") == "Per unit (index points)"
    srt = F["df"].sort_values(sort_by, ascending=False)
    if pick == "Top N overall":
        df = srt.head(topn)
        title = f"top {len(df)} by {sort_by}"
    else:
        gcol = "Outlook" if pick.endswith("market view") else "Strategy"
        order = ["Bullish", "Bearish", "Range-bound", "Big move"] if gcol == "Outlook" else list(FINDER_TYPES)
        df = srt.groupby(gcol, sort=False).head(topn)
        df = df.assign(_g=df[gcol].map({k: i for i, k in enumerate(order)})).sort_values(["_g"], kind="stable").drop(columns=["_g"])
        title = f"best {topn} for each {'market view' if gcol == 'Outlook' else 'strategy type'}, ranked by {sort_by}"
    df = df.reset_index(drop=True)
    st.markdown(f'<div class="hx-sec">{len(F["df"]):,} strategies found, showing {len(df)}: {title}</div>', unsafe_allow_html=True)
    if F["capped"]:
        st.warning(f"The search was capped at {FINDER_MAX:,} candidates per expiry. Narrow the strike range or spread width for a full search.")
    cols = ["Expiry", "Strategy", "Outlook", "Legs", "Net @ LTP", "LTP check", "Net @ Best", "Net premium", "Max profit", "Max loss", "Reward/Risk", "POP %", "Win % in view",
            "Avg payoff in view", "Delta (lots)", "Theta/day", "Vega/pt", "Walls", "GEX", "Break-even", "Spread %", "Risk"]
    show = df[cols].copy()
    if per_unit:
        for c in ("Net @ LTP", "Net @ Best", "Net premium"):
            show[c] = show[c] / F["qty"]
    tint = {"Bullish": "rgba(22,163,122,.22)", "Bearish": "rgba(229,72,77,.22)", "Range-bound": "rgba(90,162,255,.22)", "Big move": "rgba(245,158,11,.22)"}
    sty = (show.style
           .map(lambda v: f"background-color:{tint.get(v, 'transparent')};", subset=["Outlook"])
           .map(lambda v: "color:#34d399;font-weight:600;", subset=["Max profit"])
           .map(lambda v: "color:#f87171;font-weight:600;", subset=["Max loss"])
           .map(lambda v: "color:#34d399;" if v >= 0 else "color:#f87171;", subset=["Net premium", "Net @ LTP", "Net @ Best"])
           .map(lambda v: "font-weight:700;", subset=["Strategy"]))
    cc = st.column_config
    ev = st.dataframe(sty, hide_index=True, width="stretch", height=440, on_select="rerun", selection_mode="single-row", key="fnd_tbl",
                      column_config={"Expiry": cc.TextColumn(width="small"), "Strategy": cc.TextColumn(width="medium"),
                                     "Outlook": cc.TextColumn(width="small"), "Legs": cc.TextColumn(width="large"),
                                     "Net premium": cc.NumberColumn("Sidebar basis", format="%,.2f" if per_unit else "%,.0f", width="small",
                                                                    help="Positive is a net credit received, negative is a net debit paid."),
                                     "Net @ LTP": cc.NumberColumn("At LTP", format="%,.2f" if per_unit else "%,.0f", width="small",
                                                                  help="Credit or debit if both legs traded at their last traded prices."),
                                     "LTP check": cc.TextColumn("LTP", width="small",
                                                                help="Stale LTP means a leg's last traded price lies outside its current bid and ask, so the At LTP numbers are unreliable."),
                                     "Net @ Best": cc.NumberColumn("Best price", format="%,.2f" if per_unit else "%,.0f", width="small",
                                                                   help="Best case with limit orders: buy at the bid, sell at the ask. It may not fill."),
                                     "Max profit": cc.NumberColumn(format="%,.0f", width="small"),
                                     "Max loss": cc.NumberColumn(format="%,.0f", width="small"),
                                     "Reward/Risk": cc.NumberColumn("R/R", format="%.2f", width="small"),
                                     "POP %": cc.ProgressColumn("Win chance", min_value=0, max_value=100, format="%.0f%%", width="small",
                                                                help="Probability of profit at expiry from ATM IV."),
                                     "Win % in view": cc.ProgressColumn("Win in view", min_value=0, max_value=100, format="%.0f%%", width="small",
                                                                        help="Share of your expected-move band where the payoff is positive."),
                                     "Avg payoff in view": cc.NumberColumn("Avg in view", format="%,.0f", width="small"),
                                     "Delta (lots)": cc.NumberColumn("Delta", format="%.2f", width="small", help="Net delta in lots of the index."),
                                     "Theta/day": cc.NumberColumn(format="%,.0f", width="small"), "Vega/pt": cc.NumberColumn(format="%,.0f", width="small"),
                                     "Walls": cc.TextColumn("GEX walls", width="medium", help="P is the put wall, C is the call wall for that expiry."),
                                     "GEX": cc.TextColumn("Net GEX", width="small"),
                                     "Break-even": cc.TextColumn(width="small"), "Spread %": cc.NumberColumn("Spread %", format="%.1f", width="small"),
                                     "Risk": cc.TextColumn(width="small")})
    sel = ev.selection.rows if ev and ev.selection else []
    if not sel:
        st.caption("Select a row to see its payoff and to open it in Plan live.")
        return
    row = df.iloc[sel[0]]
    st.markdown(f'<div class="hx-chips"><span class="hx-chip strong">{row["Strategy"]}</span><span class="hx-chip">{row["Expiry"]}</span>'
                f'<span class="hx-chip">{row["Legs"]}</span></div>', unsafe_allow_html=True)
    item = F["store"][int(row["_i"])]
    qty = F["qty"]
    S0 = item["spot"]
    xs = np.linspace(S0 * 0.80, S0 * 1.20, 401)
    pay = np.zeros(401)
    for act, typ, k in item["legs"]:
        px = _leg_px(item["opts"][(k, typ)], act, basis)
        sg = 1 if act == "BUY" else -1
        pay += sg * ((np.maximum(xs - k, 0.0) if typ == "CE" else np.maximum(k - xs, 0.0)) - px) * qty
    f = go.Figure()
    f.add_vrect(x0=item["view_lo"], x1=item["view_hi"], fillcolor="rgba(90,162,255,0.12)", line_width=0,
                annotation_text="Your view", annotation_position="top left")
    gx = item["gex"]
    for v, nm, colr in ((gx["call_wall"], "Call wall", "#10b981"), (gx["put_wall"], "Put wall", "#ef4444"), (gx["flip"], "Flip", "#f59e0b")):
        if v:
            f.add_vline(x=v, line=dict(color=colr, width=1.6, dash="dash"), annotation_text=nm, annotation_position="bottom")
    f.add_trace(go.Scatter(x=xs, y=np.where(pay >= 0, pay, 0), mode="none", fill="tozeroy", fillcolor="rgba(22,163,122,0.2)", hoverinfo="skip", showlegend=False))
    f.add_trace(go.Scatter(x=xs, y=np.where(pay < 0, pay, 0), mode="none", fill="tozeroy", fillcolor="rgba(229,72,77,0.2)", hoverinfo="skip", showlegend=False))
    f.add_trace(go.Scatter(x=xs, y=pay, mode="lines", line=dict(color="#5aa2ff", width=2.4), showlegend=False,
                           hovertemplate="Spot %{x:,.0f}<br>₹%{y:,.0f}<extra>At expiry</extra>"))
    f.add_hline(y=0, line_color="rgba(148,163,184,0.6)", line_width=1)
    f.add_vline(x=S0, line=dict(color="#f2b84b", dash="dot"), annotation_text="Spot", annotation_position="top")
    for act, typ, k in item["legs"]:
        f.add_vline(x=k, line=dict(color="rgba(245,158,11,.4)", width=1, dash="dot"))
    f.update_layout(height=340, margin=dict(l=8, r=8, t=24, b=8), template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", xaxis_title="Spot at expiry")
    f.update_yaxes(gridcolor="rgba(148,163,184,0.15)", zeroline=False, tickprefix="₹")
    pchart(f)
    st.markdown('<div class="hx-sec">Fill price comparison</div>', unsafe_allow_html=True)
    bases = [("LTP", "Last"), ("Mid", "Mid"), ("Best price", "Best"), ("Market fill", "Bid/Ask")]
    intr_sum = np.zeros(401)
    for act, typ, k in item["legs"]:
        sg = 1 if act == "BUY" else -1
        intr_sum += sg * (np.maximum(xs - k, 0.0) if typ == "CE" else np.maximum(k - xs, 0.0))
    comp = {}
    for label, b in bases:
        nb = sum(-(1 if a == "BUY" else -1) * _leg_px(item["opts"][(k, t)], a, b) for a, t, k in item["legs"])
        pb = (intr_sum + nb) * qty
        sgb = np.sign(pb)
        be = [float(xs[i] - pb[i] * (xs[i + 1] - xs[i]) / (pb[i + 1] - pb[i])) for i in range(400) if sgb[i] != sgb[i + 1] and pb[i + 1] != pb[i]]
        mpb, mlb = float(pb.max()), float(pb.min())
        comp[label] = {"Net credit / (debit)": nb * qty, "Max profit": mpb, "Max loss": mlb,
                       "Reward / risk": (mpb / abs(mlb)) if mlb < 0 else float("nan"),
                       "Break-even": ", ".join(f"{x:,.0f}" for x in be[:3]) or "none",
                       "Win chance %": float((item["w"] * (pb > 0)).sum() * 100.0)}
    ct = pd.DataFrame(comp)
    best_v, mkt_v = comp["Best price"], comp["Market fill"]
    cost = best_v["Net credit / (debit)"] - mkt_v["Net credit / (debit)"]
    fm = lambda v: "-" if isinstance(v, float) and v != v else (f"{v:,.2f}" if isinstance(v, float) and abs(v) < 100 else (f"{v:,.0f}" if isinstance(v, (int, float)) else v))
    st.dataframe(ct.apply(lambda c: c.map(fm)), width="stretch")
    st.markdown(f'<div class="hx-chips"><span class="hx-chip">Crossing the spread costs <b class="neg">{money(cost)}</b> versus the best price</span>'
                f'<span class="hx-chip">Win chance moves <b>{comp["Market fill"]["Win chance %"]:.0f}%</b> at market to <b>{comp["Best price"]["Win chance %"]:.0f}%</b> at best</span></div>',
                unsafe_allow_html=True)
    st.caption("LTP is the last traded price and may be stale. Mid is halfway between bid and ask. Best price assumes limit orders fill at "
               "the favourable side (buy at the bid, sell at the ask), which is not guaranteed. Market fill buys at the ask and sells at the bid, "
               "so it is the realistic floor. Check profitability against Market fill.")
    dl, th = _finder_greeks(item, qty)
    legs_txt = [dict(Leg=f"{a} {k} {t}", Expiry=f"{item['expiry']:%d %b}", Price=round(_leg_px(item['opts'][(k, t)], a, basis), 2),
                     LTP=item["opts"][(k, t)]["ltp"], Check=ltp_check(item["opts"][(k, t)]), Bid=item["opts"][(k, t)]["bid"], Ask=item["opts"][(k, t)]["ask"], IV=round(item["opts"][(k, t)]["iv"] * 100, 1),
                     OI=item["opts"][(k, t)]["oi"], Volume=item["opts"][(k, t)]["vol"]) for a, t, k in item["legs"]]
    st.dataframe(pd.DataFrame(legs_txt), hide_index=True, width="stretch")
    with st.expander("Raw Dhan record for these legs"):
        st.json({f"{a} {k} {t}": item["opts"][(k, t)].get("raw", {}) for a, t, k in item["legs"]})
        st.caption("Exactly what Dhan returned for each strike. If last_price here differs from your broker screen, the difference is in Dhan's data or timing.")
    chips = [f'<span class="hx-chip">Net delta <b>{dl:,.1f}</b></span>', f'<span class="hx-chip">Theta per day <b>{money(th, True)}</b></span>',
             f'<span class="hx-chip">POP <b>{row["POP %"]:.0f}%</b></span>', f'<span class="hx-chip">Risk <b>{row["Risk"]}</b></span>']
    st.markdown(f'<div class="hx-chips">{"".join(chips)}</div>', unsafe_allow_html=True)
    st.button("Open in Plan live", type="primary", key="fnd_open", on_click=cb_finder_open, args=(int(row["_i"]),),
              help="Loads these legs into the leg editor in Plan live, where you can change prices and see Greeks and risk checks.")
    st.caption(f"Chain fetched {F['fetched']}. Prices are '{basis}' for {qty} units. Nothing is sent to the exchange.")


# ============================================================================
# APP
# ============================================================================
st.markdown(STYLE, unsafe_allow_html=True)
with st.sidebar:
    app_mode = st.radio("Mode", ["Historical replay", "Plan live", "Strategy finder"], key="app_mode",
                        help="Historical replay tests a strategy on past data. Plan live prices a new trade from the live option chain. "
                             "Strategy finder searches the live chain for the best-scoring strategies. Nothing is ever sent to the exchange.")
if app_mode == "Strategy finder":
    st.title("🔎 HedGEX Strategy Finder")
    st.caption("Search the live option chain for strategies that fit your view, ranked by reward and risk. Plan only, no orders are sent.")
elif app_mode == "Plan live":
    st.title("🎯 HedGEX Live Trade Planner")
    st.caption("Build a strategy on live prices and see payoff, Greeks and risk before you trade. Plan only, no orders are sent.")
else:
    st.title("🧪 HedGEX Historical Strategy Tester")
    st.caption("Replay a position or strategy between any two timestamps. Data is fetched only when you press the button.")

if "leg_ids" not in st.session_state:
    st.session_state["leg_ids"] = []
    for typ in ("CE", "PE"):
        _new_leg("SELL", typ, 1, "Fixed strike", 0, 1)
st.session_state.setdefault("res", None)
st.session_state.setdefault("tpl", "Choose a template")

with st.sidebar:
    source_label = st.radio("Data source", ["Live (Dhan)", "Simulated (no API)"], horizontal=True, key="data_source",
                            help="Simulated uses generated prices in the same shape as Dhan. Use it to test the layout.")
    source = "live" if source_label.startswith("Live") else "sim"
    if source == "live":
        with st.expander("Dhan connection"):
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

    st.subheader("1. Underlying")
    symbol = st.selectbox("Underlying", list(SYMBOLS), key="symbol", label_visibility="collapsed")
    if not SYMBOLS[symbol]["weekly"]:
        st.caption("Weekly expiries are available for NIFTY and SENSEX only.")
    lot = st.number_input("Lot size (qty per lot)", min_value=1, step=1, value=SYMBOLS[symbol]["lot"],
                          key=f"lot_{symbol}", help="Change this if the exchange revises the lot size.")

    if app_mode == "Historical replay":
        st.subheader("2. Entry and exit")
        basket = st.toggle("Basket entry and exit", value=True, key="basket_on",
                           help="On: every leg enters and exits together at the times below. "
                                "Off: each leg has its own entry and exit date and time, set inside the leg.")
        if not basket:
            st.caption("Leg-wise mode. Set each leg's entry and exit inside the leg. The times below are only the "
                       "starting values for the legs.")
        c1, c2 = st.columns(2)
        entry_date = c1.date_input("Entry date", value=date(2026, 11, 30), max_value=date.today(), key="g_entry_date", disabled=not basket)
        entry_time = c2.time_input("Entry time", value=dtime(9, 20), step=60, key="g_entry_time", disabled=not basket)
        exit_date = c1.date_input("Exit date", value=date(2026, 12, 1), max_value=date.today(), key="g_exit_date", disabled=not basket)
        exit_time = c2.time_input("Exit time", value=dtime(13, 30), step=60, key="g_exit_time", disabled=not basket)
        interval = st.selectbox("Bar interval", ["1", "5", "15", "25", "60"], index=1,
                                format_func=lambda v: f"{v} minute" + ("s" if v != "1" else ""))
        st.checkbox("GEX summary at entry and exit", value=True, key="gex_on",
                    help="Reads open interest of ATM-10 to ATM+10 at the entry and exit bars to show net GEX, the gamma flip "
                         "level and the call and put walls next to your strikes. It adds about 42 Dhan calls per day shown "
                         "(entry day and exit day), roughly 10 seconds each. Greeks charts need no extra calls.")
        fc1, fc2 = st.columns(2)
        fill = fc1.radio("Fill price", ["open", "close"], horizontal=True, format_func=str.capitalize,
                         help="Open is the price at the bar time. Close is the price at the end of that bar.")
        estimate = fc2.radio("Uncovered bars", ["Real only", "Estimate"], horizontal=True,
                             help="Real only uses Dhan prices and nothing else. On a bar where Dhan has no row for your strike "
                                  "(no trade in that interval) the last traded price is held and the bar is listed below the legs. "
                                  "Estimate fills such bars with a Black-Scholes price from ATM IV.")
    else:
        st.subheader("2. Live settings")
        entry_date = plan_ref_date()
        basis = st.radio("Entry price", ["Mid", "Last", "Bid/Ask"], horizontal=True, key="plan_basis",
                         help="Mid is halfway between bid and ask. Last is the last traded price. "
                              "Bid/Ask is what you would get filling at the market: buys at the ask, sells at the bid.")
        auto = st.radio("Auto refresh", ["Off", "30 s", "60 s"], horizontal=True, key="plan_auto")
        st.button("Refresh prices now", on_click=cb_refresh, width="stretch")

    go_btn = False
    if app_mode != "Strategy finder":
        st.subheader("3. Legs")
        st.selectbox("Start from a template", ["Choose a template"] + list(TEMPLATES), key="tpl", on_change=cb_template)
        render_leg_editor(symbol, entry_date)
        go_btn = st.button("Fetch and replay", type="primary", width="stretch") if app_mode == "Historical replay" else False

if app_mode == "Strategy finder":
    render_finder(source, symbol, int(lot), basis)
    st.stop()

if app_mode == "Plan live":
    {"Off": planner_static, "30 s": planner_30, "60 s": planner_60}[auto](source, symbol, int(lot), basis)
    st.stop()

if go_btn:
    cfg = dict(symbol=symbol, entry_date=entry_date, entry_time=entry_time, exit_date=exit_date, exit_time=exit_time,
               interval=interval, fill=fill, source=source, estimate=estimate, lot=int(lot),
               basket=bool(st.session_state.get("basket_on", True)), gex=bool(st.session_state.get("gex_on", True)))
    status = st.status("Fetching data", expanded=True)
    try:
        R = run_replay(cfg, collect_specs(), lambda m: status.write(m))
        new_auto = {L["lid"]: (L["auto_in"], L["auto_out"]) for L in R["legs"] if L.get("lid") is not None}
        changed = new_auto != st.session_state.get("auto_px")
        st.session_state["auto_px"] = new_auto
        status.update(label=f"Loaded {len(R['grid'])} bars", state="complete", expanded=False)
        st.session_state["res"] = R
        if changed:
            st.rerun()          # refresh the price boxes in the leg editor with the Dhan prices
    except ReplayError as e:
        st.session_state["res"] = None
        status.update(label="Could not run", state="error")
        st.error(str(e))
    except RuntimeError as e:
        st.session_state["res"] = None
        status.update(label="Dhan request failed", state="error")
        st.error(f"{e} Nothing was cached for the failed request, so you can press the button again.")

if st.session_state.get("diag"):
    with st.expander("Data diagnostics (what was requested from Dhan)", expanded=st.session_state.get("res") is None):
        st.dataframe(pd.DataFrame(st.session_state["diag"]), hide_index=True, width="stretch")
        st.caption("rows is how many bars Dhan returned for that rolling strike series. held_strike_rows is how many of "
                   "those were your exact strike. Send this table if bars are still missing.")

R = st.session_state["res"]
if R is None:
    st.info("Set the strategy in the sidebar and press **Fetch and replay**.")
    st.stop()

if R["capped"]:
    st.warning("Your exit time is after the last expiry, so the position closes at expiry.")
if R["skipped"]:
    st.caption("Skipped: " + ", ".join(R["skipped"]))
if R["est_total"]:
    st.warning(f"{R['est_total']} bar(s) were priced with a Black-Scholes estimate because the held strike was outside "
               "the strike range Dhan returned for those bars. They are shaded amber on the chart and marked * in the fills.")

for L in R["legs"]:
    if L.get("held_n"):
        st.info(f"Leg {L['i'] + 1} ({L['name']}): Dhan had no trade for this strike on {L['held_n']} bar(s), so the last "
                f"traded price was held there ({', '.join(L['held_ts'])}{' ...' if L['held_n'] > 6 else ''}).")

render_header(R)
render_hero(R)
st.markdown('<div class="hx-sec">Legs</div>', unsafe_allow_html=True)
render_legs(R)

st.markdown('<div class="hx-sec">Replay</div>', unsafe_allow_html=True)
mode = st.radio("Chart", ["Combined P&L", "Leg prices", "Spot", "Drawdown"], horizontal=True,
                label_visibility="collapsed")
pchart(make_chart(R, mode))

t1, t2, t3, t4, t5, t6, t7 = st.tabs(["Fills", "Payoff", "Daily", "Bar data", "Greeks", "GEX", "Expiry gamma"])
with t1:
    render_fills(R)
    st.download_button("Download fills as CSV", fills_dataframe(R).to_csv(index=False).encode(),
                       "strategy_fills.csv", "text/csv")
with t2:
    fig, info = payoff_figure(R)
    if fig is None:
        st.info("The payoff diagram needs every leg on the same expiry. Calendar and diagonal spreads are shown in the replay only.")
    else:
        pchart(fig)
        chips = [f'<span class="hx-chip">Max profit in range <b class="pos">{money(info["max"], True)}</b></span>',
                 f'<span class="hx-chip">Max loss in range <b class="neg">{money(info["min"])}</b></span>']
        chips += [f'<span class="hx-chip">Break-even <b>{b:,.0f}</b></span>' for b in info["be"]]
        st.markdown(f'<div class="hx-chips">{"".join(chips)}</div>', unsafe_allow_html=True)
        st.caption("Payoff at expiry from the entry prices, spot range of ±7% around the entry spot.")
    render_hist_payoff(R)
with t3:
    render_daily(R)
with t4:
    B = bars_dataframe(R)
    st.dataframe(B, hide_index=True, height=380, width="stretch")
    st.download_button("Download bar data as CSV", B.to_csv(index=False).encode(), "strategy_bars.csv", "text/csv")
with t5:
    render_greeks(R)
with t6:
    render_gex(R)
with t7:
    render_expiry_gamma(R)
