from __future__ import annotations

import io
import math
import re
import smtplib
import time
import wave
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.mime.text import MIMEText
from typing import Any, Optional

import numpy as np
import pandas as pd
import requests
import streamlit as st

try:
    from astropy.io import fits
    SKYMAP_OK = True
except Exception:
    SKYMAP_OK = False

try:
    from scipy.signal import butter, sosfiltfilt, welch
    import h5py
    AUDIO_OK = True
except Exception:
    AUDIO_OK = False

GRACEDB_BASE = "https://gracedb.ligo." + "org"
GRACEDB_SUPEREVENTS = f"{GRACEDB_BASE}/api/superevents/"
VIZIER_BASE = "https://cds.unistra." + "fr/viz-bin/asu-tsv"
GWTC_JSON = "https://gwosc." + "org/eventapi/json/GWTC/"
ALERCE_API = "https://api.alerce." + "online/ztf/v1/objects/"
AVRO_STAMP = "https://avro.alerce." + "online/get_stamp"

HEADERS = {
    "User-Agent": "SignalHunter-PRO-BOINC/5.0 (Timur Gurov)",
    "Accept": "application/json",
}

st.set_page_config(page_title="Timur Gurov — ЦУП Einstein@Home / LIGO / ZTF PRO", page_icon="🛰️", layout="wide")

st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at top right, #090e1a, #020409 92%);
        color: #f8fafc;
    }
    h1, h2, h3 { color: #f8fafc !important; }
    h2 { font-size: 1.45rem !important; }
    h3 { font-size: 1.15rem !important; }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.96), rgba(30, 41, 59, 0.85));
        border: 1px solid #2563eb;
        padding: 12px 16px;
        border-radius: 10px;
    }
    div[data-testid="stMetricValue"], div[data-testid="stMetricLabel"] { color: #f8fafc !important; }
    label[data-testid="stWidgetLabel"] p { color: #e2e8f0 !important; font-weight: 600 !important; }
    button[data-baseweb="tab"] { color: #cbd5e1 !important; font-weight: 600 !important; }
    button[data-baseweb="tab"][aria-selected="true"] { color: #38bdf8 !important; }
    div.stButton > button { border-radius: 8px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

for k, v in [
    ("auto_run", False),
    ("batch_offset", 0),
    ("ztf_page", 1),
    ("processed_wu", 0),
    ("journal_log", []),
    ("emailed_ids", set()),
]:
    if k not in st.session_state:
        st.session_state[k] = v

@dataclass
class MassInfo:
    total_msun: Optional[float] = None
    m1_msun: Optional[float] = None
    m2_msun: Optional[float] = None
    final_msun: Optional[float] = None
    chirp_msun: Optional[float] = None
    category: str = "BBH"
    is_super_rare: bool = False
    what_is_it: str = "🕳️ Слияние двух чёрных дыр"
    simple_note: str = "Штатное слияние чёрных дыр звёздной массы"
    radius_km: Optional[float] = None
    energy_radiated_msun: Optional[float] = None

@dataclass
class SkymapInfo:
    ra: Optional[float] = None
    dec: Optional[float] = None
    area90_deg2: Optional[float] = None
    distance_mpc: Optional[float] = None
    skymap_png_url: Optional[str] = None

@dataclass
class OpticalDiscovery:
    oid: str
    ra: float
    dec: float
    cls_name: str
    prob_pct: float
    ndet: int
    duration_days: float
    symmetry_score: float
    symmetry_verdict: str
    is_truly_new: bool
    catalog_status: str
    pulsar_nearby: list[str]
    candid: Optional[int]
    first_mjd: float
    first_mag: str
    band_filter: str
    mags_curve: list[float]

@dataclass
class Candidate:
    source_id: str
    timestamp: float
    far_hz: Optional[float]
    snr: Optional[float]
    labels: list[str]
    skymap: SkymapInfo
    mass: MassInfo
    ztf_hits: list[OpticalDiscovery] = field(default_factory=list)
    pulsar_hits: list[str] = field(default_factory=list)
    score: int = 0
    verdict: str = "🟡 Наблюдение"
    simple_explanation: str = ""
    in_gwtc: bool = False
    is_fallback: bool = False

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_image_bytes(url: Optional[str]) -> Optional[bytes]:
    if not url:
        return None
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        if r.ok and r.content and len(r.content) > 400:
            return r.content
    except Exception:
        pass
    return None

def get_sky_photo_bytes(ra: float, dec: float) -> Optional[bytes]:
    urls = [
        f"https://legacysurvey.org{ra}&dec={dec}&size=420&layer=ls-dr10&pixscale=0.5",
        "https://cds.unistra." + f"fr/hips-to-fits/fits?hips=CDS/P/DSS2/color&width=420&height=420&fov=0.35&ra={ra}&dec={dec}&format=jpg",
    ]
    for u in urls:
        data = fetch_image_bytes(u)
        if data:
            return data
    return None

def abs_url(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    return url if url.startswith("http") else GRACEDB_BASE + (url if url.startswith("/") else "/" + url)

def parse_ts(s: Any) -> float:
    if not s:
        return 0.0
    if isinstance(s, (int, float)):
        return float(s)
    txt = str(s).strip().replace(" UTC", "+00:00").replace("Z", "+00:00")
    if "T" not in txt and " " in txt:
        txt = txt.replace(" ", "T", 1)
    try:
        return datetime.fromisoformat(txt).timestamp()
    except Exception:
        return 0.0

def to_float(x: Any) -> Optional[float]:
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, dict):
        for k in ("best", "value", "median", "mean"):
            if isinstance(x.get(k), (int, float)):
                return float(x[k])
        return None
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(x))
    return float(m.group()) if m else None

def deep_find(obj: Any, keys: tuple[str, ...], depth: int = 6) -> Any:
    if depth < 0:
        return None
    if isinstance(obj, dict):
        lmap = {str(k).lower(): v for k, v in obj.items()}
        for k in keys:
            if k.lower() in lmap and lmap[k.lower()] is not None:
                return lmap[k.lower()]
        for v in obj.values():
            if isinstance(v, (dict, list)):
                res = deep_find(v, keys, depth - 1)
                if res is not None:
                    return res
    elif isinstance(obj, list):
        for it in obj:
            if isinstance(it, (dict, list)):
                res = deep_find(it, keys, depth - 1)
                if res is not None:
                    return res
    return None

def format_far_human(far: Optional[float]) -> str:
    if far is None or far <= 0:
        return "подтверждено каталогом"
    years = (1.0 / far) / (365.25 * 86400.0)
    if years >= 1000:
        return f"1 сбой за {years:,.0f} лет (эталон)"
    if years >= 1:
        return f"1 сбой за {years:.1f} лет (высокая)"
    days = (1.0 / far) / 86400.0
    if days >= 1:
        return f"1 сбой за {days:.1f} дней (средняя)"
    return "слабый сигнал (возможен шум)"

def extract_masses_simple(meta: dict, labels: list[str], p_astro: dict) -> MassInfo:
    m1 = to_float(deep_find(meta, ("mass_1_source", "mass1_source")))
    m2 = to_float(deep_find(meta, ("mass_2_source", "mass2_source")))
    chirp = to_float(deep_find(meta, ("chirp_mass_source", "chirp_mass")))
    final_m = to_float(deep_find(meta, ("final_mass_source", "final_mass")))
    info = MassInfo(m1_msun=m1, m2_msun=m2, final_msun=final_m, chirp_msun=chirp)

    if m1 and m2:
        info.total_msun = m1 + m2
        info.radius_km = round(2.95 * (final_m or info.total_msun), 1)
        if final_m and info.total_msun > final_m:
            info.energy_radiated_msun = round(info.total_msun - final_m, 2)
        if m1 < 2.5 and m2 < 2.5:
            info.category = "BNS"
            info.is_super_rare = True
            info.what_is_it = "💎💫 Сверхредко: Столкновение нейтронных звёзд"
        elif m1 >= 3.0 and m2 < 2.5:
            info.category = "NSBH"
            info.is_super_rare = True
            info.what_is_it = "💎🕳️💫 Сверхредко: Чёрная дыра поглотила нейтронную звезду"
        elif info.total_msun >= 100.0:
            info.category = "IMBH"
            info.is_super_rare = True
            info.what_is_it = f"💎🕳️ Сверхредко: Слияние гигантов ({info.total_msun:.0f} M☉)"
        else:
            info.category = "BBH"
            info.what_is_it = "🕳️ Слияние двух чёрных дыр"
        info.simple_note = f"Объект 1: {m1:.1f} M☉, Объект 2: {m2:.1f} M☉"
        return info

    if isinstance(p_astro, dict) and p_astro:
        bns = float(p_astro.get("BNS") or 0)
        nsbh = float(p_astro.get("NSBH") or 0)
        bbh = float(p_astro.get("BBH") or 0)
        best_val = max(bns, nsbh, bbh)
        if best_val > 0:
            if best_val == bns:
                info.category = "BNS"
                info.is_super_rare = True
                info.what_is_it = f"💎💫 Сверхредко: Нейтронные звёзды ({bns*100:.0f}%)"
                info.simple_note = "Сверхплотные нейтронные звёзды (1.2–2.2 массы Солнца)"
                return info
            elif best_val == nsbh:
                info.category = "NSBH"
                info.is_super_rare = True
                info.what_is_it = f"💎🕳️💫 Сверхредко: ЧД + нейтронная звезда ({nsbh*100:.0f}%)"
                info.simple_note = "Чёрная дыра разорвала нейтронную звезду"
                return info
            elif best_val == bbh:
                info.category = "BBH"
                info.what_is_it = f"🕳️ Слияние двух чёрных дыр ({bbh*100:.0f}%)"
                info.simple_note = "Штатное слияние чёрных дыр звёздной массы"
                return info

    up = [l.upper() for l in labels]
    if any("BNS" in l for l in up):
        info.category = "BNS"
        info.is_super_rare = True
        info.what_is_it = "💎💫 Сверхредко: Столкновение нейтронных звёзд"
        info.simple_note = "Лёгкие сверхплотные объекты"
    elif any("NSBH" in l for l in up):
        info.category = "NSBH"
        info.is_super_rare = True
        info.what_is_it = "💎🕳️💫 Сверхредко: ЧД + нейтронная звезда"
        info.simple_note = "Чёрная дыра разорвала нейтронную звезду"
    elif chirp:
        info.category = "BNS" if chirp < 2.2 else ("IMBH" if chirp > 45 else "BBH")
        info.is_super_rare = (chirp < 2.2 or chirp > 45)
        info.what_is_it = "💎💫 Сверхредко: Нейтронные звёзды" if chirp < 2.2 else "🕳️ Слияние двух чёрных дыр"
        info.simple_note = f"Эффективный вес пары: ~{chirp:.1f} масс Солнца"
    return info

def uniq_to_radec(uniq_val: int) -> tuple[float, float]:
    order = max(0, (int(uniq_val).bit_length() - 3) // 2)
    nside = 1 << order
    ipix = int(uniq_val) - (1 << (2 * order + 2))
    x = y = 0
    for i in range(order):
        x |= ((ipix >> (2 * i)) & 1) << i
        y |= ((ipix >> (2 * i + 1)) & 1) << i
    face = ipix >> (2 * order)
    jrll = [2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]
    jpll = [1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7]
    jr = jrll[face] * nside - x - y - 1
    if jr < nside:
        z = 1.0 - (jr * jr) / (3.0 * nside * nside)
        nr, kshift = jr, 0
    elif jr > 3 * nside:
        jr_s = 4 * nside - jr
        z = (jr_s * jr_s) / (3.0 * nside * nside) - 1.0
        nr, kshift = jr_s, 0
    else:
        z = (2 * nside - jr) / (1.5 * nside)
        nr, kshift = nside, (jr - nside) & 1
    jp = (jpll[face] * nr + x - y + 1 + kshift) // 2
    if jp > 4 * nside:
        jp -= 4 * nside
    if jp < 1:
        jp += 4 * nside
    phi = (jp - 0.5 * (kshift + 1)) * (math.pi / (2.0 * nr))
    return math.degrees(phi) % 360.0, math.degrees(math.asin(max(-1.0, min(1.0, z))))

@st.cache_data(ttl=3600, show_spinner=False)
def read_skymap_fast(url: str) -> dict:
    if not SKYMAP_OK or not url:
        return {}
    try:
        r = requests.get(url, timeout=20, headers={"User-Agent": HEADERS["User-Agent"]})
        if not r.ok:
            return {}
        with fits.open(io.BytesIO(r.content)) as hdul:
            hdu = next((h for h in hdul if h.data is not None and getattr(h.data, "names", None)), None)
            if hdu is None:
                return {}
            data, hdr = hdu.data, hdu.header
            cm = {str(n).lower(): n for n in data.names}
            dist = to_float(hdr.get("DISTMEAN"))
            if dist is None and "distmean" in cm:
                vals = np.asarray(data[cm["distmean"]], dtype=float)
                vals = vals[np.isfinite(vals) & (vals > 0)]
                if len(vals) > 0:
                    dist = float(np.median(vals))
            if "uniq" in cm and "probdensity" in cm:
                uniq = np.asarray(data[cm["uniq"]], dtype=np.int64)
                dens = np.asarray(data[cm["probdensity"]], dtype=float)
                orders = np.array([max(0, (int(u).bit_length() - 3) // 2) for u in uniq])
                nsides = 1 << orders
                areas_deg2 = (4.0 * math.pi / (12.0 * (nsides.astype(float) ** 2))) * (180.0 / math.pi) ** 2
                probs = np.maximum(dens, 0.0) * areas_deg2
                best_i = int(np.argmax(probs))
                ra, dec = uniq_to_radec(int(uniq[best_i]))
                idx_sort = np.argsort(probs)[::-1]
                tot = float(np.sum(probs)) or 1.0
                cum = area90 = 0.0
                for k in idx_sort:
                    cum += float(probs[k]) / tot
                    area90 += float(areas_deg2[k])
                    if cum >= 0.90:
                        break
                return {"ra": ra, "dec": dec, "area90": area90, "dist": dist}
    except Exception:
        pass
    return {}

def analyze_lightcurve_profile(mags: list[float]) -> tuple[float, str]:
    if len(mags) < 5:
        return 30.0, "⏳ Мало точек замеров (<5)"
    arr = np.array(mags, dtype=float)
    peak_idx = int(np.argmax(arr))
    peak_val, base_val = arr[peak_idx], np.median(arr)
    amp = peak_val - base_val
    if amp < 0.35:
        return 15.0, "⚠️ Слабый перепад яркости (шум)"
    if peak_idx < 1 or peak_idx > len(arr) - 2:
        return 45.0, "📈 Неполный профиль (рост или спад)"
    sym_diff = abs(np.mean(arr[:peak_idx]) - np.mean(arr[peak_idx + 1:])) / (amp + 1e-5)
    if np.sum(arr > (base_val + 0.75 * amp)) > max(4, len(arr) * 0.28):
        return 20.0, "🔄 Повторные вспышки (переменная звезда)"
    score = max(0.0, min(98.0, round((1.0 - sym_diff) * 100.0, 1)))
    return score, (f"🕳️ Симметричный колокол линзы / взрыва ({score}%)" if score >= 70.0 else f"💥 Резкий всплеск сверхновой ({score}%)")

@st.cache_data(ttl=3600, show_spinner=False)
def check_atnf_pulsars(ra: float, dec: float, radius_arcmin: float = 15.0) -> list[str]:
    try:
        url = f"{VIZIER_BASE}?-source=B/psr&-c={ra}+{dec}&-c.rm={radius_arcmin}&-out=PSRJ,P0"
        txt = requests.get(url, timeout=8).text
        if not txt or "<html" in txt.lower():
            return []
        lines = [l.strip() for l in txt.splitlines() if l.strip() and not l.startswith(("#", "-", "_"))]
        if len(lines) > 2:
            res = []
            for row in lines[2:6]:
                parts = row.split("\t")
                psr_name = parts[0].strip()
                period = f" (P={parts[1].strip()} с)" if len(parts) > 1 and parts[1].strip() else ""
                res.append(f"PSR {psr_name}{period}")
            return res
    except Exception:
        pass
    return []

@st.cache_data(ttl=3600, show_spinner=False)
def verify_optical_novelty(oid: str, ra: float, dec: float) -> tuple[bool, str]:
    try:
        xm = requests.get(f"{ALERCE_API}{oid}/xmatch", timeout=4).json()
        if isinstance(xm, list) and len(xm) > 0:
            for item in xm:
                cid = str(item.get("catid", "")).lower()
                if "tns" in cid:
                    return False, "📚 Уже оформлен в TNS"
                if "vsx" in cid or "aavso" in cid:
                    return False, "📚 Есть в каталоге звёзд VSX"
    except Exception:
        return False, "⏳ Ошибка сверки ALeRCE"
    try:
        vsx_url = f"{VIZIER_BASE}?-source=B/vsx/vsx&-c={ra}+{dec}&-c.rs=10&-out=Name"
        txt = requests.get(vsx_url, timeout=5).text
        if txt and "<html" not in txt.lower():
            lines = [l.strip() for l in txt.splitlines() if l.strip() and not l.startswith(("#", "-", "_"))]
            if len(lines) > 2:
                return False, "📚 Есть в каталоге звёзд VSX"
        else:
            return False, "⏳ Таймаут каталога VSX"
    except Exception:
        return False, "⏳ Таймаут каталога VSX"
    return True, "✨ Чисто в VSX и ALeRCE (проверь TNS!)"

def get_json(url: Optional[str], timeout: int = 15) -> dict:
    if not url:
        return {}
    url = abs_url(url)
    for params in ({"format": "json"}, None):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if r.ok:
                return r.json()
        except Exception:
            pass
    return {}

@st.cache_data(ttl=86400, show_spinner=False)
def get_gwtc_catalog() -> dict:
    try:
        r = requests.get(GWTC_JSON, headers=HEADERS, timeout=25)
        if r.ok:
            return r.json().get("events") or {}
    except Exception:
        pass
    return {}

@st.cache_data(ttl=60, show_spinner=False)
def fetch_gracedb_batch(limit: int, offset: int) -> list[dict]:
    evs = []
    try:
        r = requests.get(
            GRACEDB_SUPEREVENTS,
            params={"format": "json", "count": limit, "offset": offset, "query": "category: Production"},
            headers=HEADERS,
            timeout=15
        )
        if r.ok:
            evs = r.json().get("superevents", [])
    except Exception:
        pass
    evs = [e for e in evs if str(e.get("superevent_id") or "").startswith("S") and not str(e.get("superevent_id") or "").startswith("MS")]
    if not evs:
        gwtc = get_gwtc_catalog()
        sorted_items = sorted(gwtc.items(), key=lambda kv: float(kv[1].get("GPS") or 0), reverse=True)
        slice_items = sorted_items[offset : offset + limit] or sorted_items[:limit]
        for k, v in slice_items:
            gps = float(v.get("GPS") or 0)
            unix_ts = gps + 315964782.0 if gps > 0 else 0.0
            evs.append({
                "superevent_id": str(v.get("commonName") or k),
                "created": unix_ts,
                "far": (float(v.get("far")) / (365.25 * 86400.0)) if v.get("far") else None,
                "labels": [v.get("catalog.shortName", "GWTC")],
                "_ts": unix_ts,
                "_fb": True,
                "_gwtc_item": v,
            })
        return evs
    for e in evs:
        e["_ts"] = parse_ts(e.get("created"))
        e["_fb"] = False
    return sorted(evs, key=lambda x: x["_ts"], reverse=True)

def build_optical_object(obj: dict, check_pulsars: bool = False) -> Optional[OpticalDiscovery]:
    oid = obj.get("oid", "")
    cls = obj.get("class", "")
    ra_v = round(float(obj.get("meanra", 0)), 5)
    dec_v = round(float(obj.get("meandec", 0)), 5)
    firstmjd = float(obj.get("firstmjd", 0))
    lastmjd = float(obj.get("lastmjd", 0))
    dur = round(max(0.0, lastmjd - firstmjd), 1)
    ndet = int(obj.get("ndet", 0))
    prob_pct = round(float(obj.get("probability", 0)) * 100, 1)

    dets = []
    try:
        dets = requests.get(f"{ALERCE_API}{oid}/detections", timeout=5).json()
    except Exception:
        pass

    mags, candid, first_mag, flt = [], None, "-", "-"
    if isinstance(dets, list) and dets:
        ras = [float(d.get("ra", 0)) for d in dets if d.get("ra")]
        decs = [float(d.get("dec", 0)) for d in dets if d.get("dec")]
        if ras and decs and ((max(ras) - min(ras)) > 0.0006 or (max(decs) - min(decs)) > 0.0006):
            return None
        mags = [round(max(0.1, 22.0 - float(d.get("magpsf", 20.0))), 2) for d in dets if d.get("magpsf")]
        candid = dets[-1].get("candid")
        first_mag = f"{float(dets[0].get('magpsf', 0)):.2f}"
        flt = "g" if dets[0].get("fid") == 1 else "r"

    sym_score, sym_verdict = analyze_lightcurve_profile(mags)
    is_new, cat_status = verify_optical_novelty(oid, ra_v, dec_v)
    psr_list = check_atnf_pulsars(ra_v, dec_v, radius_arcmin=15.0) if check_pulsars else []

    return OpticalDiscovery(
        oid=oid, ra=ra_v, dec=dec_v, cls_name=cls, prob_pct=prob_pct,
        ndet=ndet, duration_days=dur, symmetry_score=sym_score, symmetry_verdict=sym_verdict,
        is_truly_new=is_new, catalog_status=cat_status, pulsar_nearby=psr_list,
        candid=candid, first_mjd=round(firstmjd, 5), first_mag=first_mag, band_filter=flt, mags_curve=mags
    )

@st.cache_data(ttl=1800, show_spinner=False)
def search_ztf_counterparts(ra: float, dec: float, radius_arcsec: float = 3600.0) -> list[OpticalDiscovery]:
    out = []
    try:
        url = f"{ALERCE_API}?ra={ra}&dec={dec}&radius={radius_arcsec}&page_size=5&order_by=lastmjd&order_mode=DESC"
        items = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12).json().get("items", [])
        for it in items[:4]:
            od = build_optical_object(it, check_pulsars=False)
            if od:
                out.append(od)
    except Exception:
        pass
    return out

@st.cache_data(ttl=120, show_spinner=False)
def scan_ztf_by_mode(page_num: int, pulsar_mode: bool) -> list[OpticalDiscovery]:
    out = []
    try:
        if pulsar_mode:
            url = f"{ALERCE_API}?classifier=lc_classifier&class=Periodic&probability=0.5&ndet=8&page={page_num}&page_size=10"
        else:
            url = f"{ALERCE_API}?classifier=lc_classifier&probability=0.55&ndet=4&page={page_num}&page_size=14&order_by=firstmjd&order_mode=DESC"
        items = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15).json().get("items", [])
        for obj in items:
            cls = obj.get("class", "")
            if not pulsar_mode:
                if cls in ("AGN", "QSO", "Blazar", "YSO", "Periodic", "RRL", "CEP", "E"):
                    continue
                if (float(obj.get("lastmjd", 0)) - float(obj.get("firstmjd", 0))) > 90.0:
                    continue
            od = build_optical_object(obj, check_pulsars=pulsar_mode)
            if od:
                out.append(od)
    except Exception:
        pass
    return out

@st.cache_data(ttl=86400, show_spinner=False)
def load_real_ligo_audio(category: str) -> tuple[Optional[bytes], Optional[np.ndarray], Optional[pd.DataFrame], str]:
    if not AUDIO_OK:
        return None, None, None, "Не установлены библиотеки scipy / h5py"
    events = get_gwtc_catalog()
    if not events:
        return None, None, None, "Архив звуков GWOSC временно недоступен"
    prefs = {"BNS": ("GW170817", "GW190425"), "NSBH": ("GW200115", "GW230529"), "BBH": ("GW250114", "GW150914", "GW190521")}.get(category, ("GW250114", "GW150914"))
    chosen, name = None, ""
    for p in prefs:
        for k, v in events.items():
            cn = str(v.get("commonName") or k)
            if cn.startswith(p):
                chosen, name = v, cn
                break
        if chosen:
            break
    if not chosen:
        k0 = next(iter(events))
        chosen, name = events[k0], str(events[k0].get("commonName") or k0)
    detail = get_json(chosen.get("jsonurl"), timeout=20)
    ev_dict = detail.get("events") or {}
    if not ev_dict:
        return None, None, None, "Нет метаданных события в GWOSC"
    inner = next(iter(ev_dict.values()))
    merger_gps = to_float(inner.get("GPS"))
    streams = [s for s in (inner.get("strain") or []) if str(s.get("format", "")).lower() == "hdf5" and int(s.get("sampling_rate") or 0) == 4096 and s.get("url")]
    if not streams:
        return None, None, None, f"Для {name} не найдены аудиофайлы детекторов"
    streams.sort(key=lambda x: (0 if x.get("detector") == "H1" else 1, int(x.get("duration") or 9999)))
    h5_url, det = streams[0]["url"], streams[0].get("detector", "H1")
    try:
        resp = requests.get(h5_url, timeout=50)
        resp.raise_for_status()
        with h5py.File(io.BytesIO(resp.content), "r") as f:
            strain = np.asarray(f["strain/Strain"], dtype=float)
            fs = 4096
            gps_start = next((float(f[k][()]) for k in ("meta/GPSstart", "meta/GPS/start") if k in f), None)
        win = 6 * fs
        center = int((merger_gps - gps_start) * fs) if (merger_gps and gps_start) else len(strain) // 2
        s_idx = max(0, min(len(strain) - win, center - win // 2))
        seg = np.nan_to_num(strain[s_idx : s_idx + win])
        seg = seg - np.mean(seg)
        sos = butter(4, [35.0, 350.0], btype="bandpass", fs=fs, output="sos")
        filt = sosfiltfilt(sos, seg)
        fade = int(0.15 * fs)
        filt[:fade] *= np.linspace(0, 1, fade)
        filt[-fade:] *= np.linspace(1, 0, fade)
        norm = 0.85 * (filt / (np.max(np.abs(filt)) or 1.0))
        pcm = (np.clip(norm, -1.0, 1.0) * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(fs)
            wf.writeframes(pcm.tobytes())
        wave_preview = norm[:: max(1, len(norm) // 450)]
        freqs, psd = welch(filt, fs=fs, nperseg=1024)
        mask = (freqs >= 30) & (freqs <= 400)
        spec_df = pd.DataFrame({"Частота (Гц)": freqs[mask], "Мощность волны": psd[mask]}).set_index("Частота (Гц)")
        return buf.getvalue(), wave_preview, spec_df, f"Подлинная запись {name} (детектор LIGO {det}, 6 сек. вокруг удара)"
    except Exception as exc:
        return None, None, None, f"Ошибка загрузки записи: {exc}"

def build_candidate(se: dict, gwtc_names: set[str]) -> Candidate:
    sid = se.get("superevent_id") or se.get("graceid") or "unknown"
    ts = se.get("_ts") or parse_ts(se.get("created"))

    if "_gwtc_item" in se:
        gitem = se["_gwtc_item"]
        far = to_float(se.get("far"))
        snr = to_float(gitem.get("network_matched_filter_snr"))
        labels = list(se.get("labels") or [])
        mass = extract_masses_simple(gitem, labels, {})
        dist = to_float(gitem.get("luminosity_distance"))
        ra_v = dec_v = area_v = None
        detail = get_json(gitem.get("jsonurl"), timeout=8)
        ev_dict = detail.get("events") or {}
        if ev_dict:
            inner = next(iter(ev_dict.values()))
            ra_v = to_float(deep_find(inner, ("ra", "right_ascension")))
            dec_v = to_float(deep_find(inner, ("dec", "declination")))
            area_v = to_float(deep_find(inner, ("sky_area", "area_90")))
            if dist is None:
                dist = to_float(deep_find(inner, ("luminosity_distance",)))
            if ra_v is None:
                for p_info in (inner.get("parameters") or {}).values():
                    if isinstance(p_info, dict) and ".fits" in str(p_info.get("data_url", "")).lower():
                        sm = read_skymap_fast(p_info["data_url"])
                        if sm:
                            ra_v, dec_v, area_v = sm.get("ra"), sm.get("dec"), sm.get("area90")
                            dist = sm.get("dist") or dist
                            break
        skymap = SkymapInfo(ra=ra_v, dec=dec_v, area90_deg2=area_v, distance_mpc=dist)
        ztf_hits = search_ztf_counterparts(ra_v, dec_v, radius_arcsec=3600.0) if ra_v is not None else []
        psr_hits = check_atnf_pulsars(ra_v, dec_v) if ra_v is not None else []
        score = 55 + (25 if mass.is_super_rare else 0) + (min(20, int(snr)) if snr else 0)
        return Candidate(
            source_id=sid, timestamp=ts, far_hz=far, snr=snr, labels=labels, skymap=skymap, mass=mass,
            ztf_hits=ztf_hits, pulsar_hits=psr_hits, score=min(100, score),
            verdict="💎 Сверхредкое (Каталог GWTC)" if mass.is_super_rare else "🔵 Подтверждено (Каталог GWTC)",
            simple_explanation="Реальное столкновение из итогового научного каталога LIGO / Virgo.",
            in_gwtc=True, is_fallback=True
        )

    se_links = se.get("links") or {}
    se_self = se_links.get("self") or f"{GRACEDB_SUPEREVENTS}{sid}/"
    se_data = get_json(se_self) or se
    labels = list(se_data.get("labels") or se.get("labels") or [])
    pref_id = se_data.get("preferred_event") or se.get("preferred_event")
    pref_url = (se_data.get("links") or {}).get("preferred_event") or (f"{GRACEDB_BASE}/api/events/{pref_id}/" if pref_id else None)
    ev_data = get_json(pref_url) if pref_url else {}
    far = to_float(se_data.get("far") or ev_data.get("far"))
    snr = to_float(deep_find(ev_data, ("snr", "network_snr")))
    p_astro = get_json(pref_url.rstrip("/") + "/files/p_astro.json", timeout=6) if pref_url else {}
    mass = extract_masses_simple({"se": se_data, "ev": ev_data}, labels, p_astro)

    ra_v = to_float(deep_find(ev_data, ("ra", "right_ascension")))
    dec_v = to_float(deep_find(ev_data, ("dec", "declination")))
    dist_v = to_float(deep_find(ev_data, ("distance", "luminosity_distance")))
    area_v = skymap_png = skymap_url = None

    for base_u in (se_self, pref_url):
        if not base_u:
            continue
        f_json = get_json(base_u.rstrip("/") + "/files/")
        if isinstance(f_json, dict):
            for fname in f_json.keys():
                fl = fname.lower()
                if not skymap_png and fl.endswith(".png") and any(w in fl for w in ("bayestar", "bilby", "skymap")):
                    skymap_png = base_u.rstrip("/") + "/files/" + fname
                if not skymap_url and ".fits" in fl and any(w in fl for w in ("bayestar", "bilby", "skymap", "multiorder")):
                    skymap_url = base_u.rstrip("/") + "/files/" + fname

    if skymap_url:
        sm = read_skymap_fast(skymap_url)
        if sm:
            ra_v = sm.get("ra") if sm.get("ra") is not None else ra_v
            dec_v = sm.get("dec") if sm.get("dec") is not None else dec_v
            area_v = sm.get("area90")
            dist_v = sm.get("dist") if sm.get("dist") is not None else dist_v

    skymap = SkymapInfo(ra=ra_v, dec=dec_v, area90_deg2=area_v, distance_mpc=dist_v, skymap_png_url=skymap_png)
    ztf_hits = search_ztf_counterparts(ra_v, dec_v, radius_arcsec=3600.0) if ra_v is not None else []
    psr_hits = check_atnf_pulsars(ra_v, dec_v) if ra_v is not None else []

    in_gwtc = any(str(x).upper() in gwtc_names for x in (sid, pref_id) if x)
    up_labels = [l.upper() for l in labels]
    is_bad = any(x in up_labels for x in ("DQV", "INJ", "NOISE", "RETRACTED"))

    score = 25 + (25 if mass.is_super_rare else 0) + (35 if far and far < 1e-8 else (20 if far and far < 1e-6 else 0)) + (15 if not in_gwtc else 0) + (5 if ztf_hits else 0)
    if is_bad:
        verdict, expl = "🔴 Помеха (отбраковано)", "Детекторы пометили этот сигнал как технический шум."
    elif not in_gwtc and score >= 65:
        verdict, expl = "🟢 СВЕЖИЙ КАНДИДАТ (Проверь вспышки рядом!)", "Волну поймали детекторы LIGO, а если ты найдёшь её световую вспышку в ZTF — это твоё открытие!"
    elif in_gwtc:
        verdict, expl = "🔵 Подтверждено (Каталог GWTC)", "Реальное столкновение, проверенное учёными."
    else:
        verdict, expl = "🟡 Наблюдение", "Сигнал зафиксирован, требуется дополнительная проверка."

    return Candidate(
        source_id=sid, timestamp=ts, far_hz=far, snr=snr, labels=labels, skymap=skymap, mass=mass,
        ztf_hits=ztf_hits, pulsar_hits=psr_hits, score=min(100, score), verdict=verdict,
        simple_explanation=expl, in_gwtc=in_gwtc, is_fallback=bool(se.get("_fb"))
    )

# ============================================================================
# ИНТЕРФЕЙС ЦЕНТРА УПРАВЛЕНИЯ (EINSTEIN@HOME / BOINC NODE)
# ============================================================================

st.header("🛰️ ЦУП Распределённых Вычислений LIGO / Пульсары / ZTF — Timur Gurov")
st.caption("Архитектура Einstein@Home / BOINC • Пакетный анализ гравитационных волн, радиопульсаров ATNF и снимков неба ZTF")

with st.sidebar:
    st.header("⚙️ Параметры узла BOINC")
    target_choice = st.radio(
        "Канал поиска:",
        [
            "💎 Сверхредкие слияния (Нейтронные звёзды / ЧД+НЗ / Гиганты)",
            "📻 Поиск Пульсаров (Каталог ATNF + периодические ZTF)",
            "🕳️ Все боевые события LIGO (включая обычные ЧД)",
        ]
    )
    batch_size = st.slider("Размер пакета (Workunit):", 4, 15, 8)
    st.divider()
    st.subheader("📧 Алерты на Gmail")
    email_to = st.text_input("Почта для находок:", placeholder="name@gmail.com")
    st.divider()
    st.write(f"**Текущий пакет LIGO:** №{(st.session_state.batch_offset // batch_size) + 1}")
    st.write(f"**Текущий пакет ZTF:** стр. №{st.session_state.ztf_page}")
    st.write(f"**Обработано Workunits:** {st.session_state.processed_wu}")
    if st.button("⏮ Сбросить узел на 1-й пакет", use_container_width=True):
        st.session_state.batch_offset = 0
        st.session_state.ztf_page = 1
        st.session_state.auto_run = False
        st.rerun()

c_run, c_stop, c_step = st.columns([1.3, 0.8, 1.4])
if c_run.button("▶️ ЗАПУСТИТЬ АВТО-УЗЕЛ (BOINC)", type="primary", use_container_width=True):
    st.session_state.auto_run = True
    st.rerun()
if c_stop.button("⏹ ПАУЗА", use_container_width=True):
    st.session_state.auto_run = False
    st.rerun()
if c_step.button("⏭ Просчитать 1 пакет вручную", use_container_width=True):
    st.session_state.batch_offset += batch_size
    st.session_state.ztf_page += 1
    st.rerun()

is_pulsar_mode = "Пульсаров" in target_choice
is_super_rare_mode = "Сверхредкие" in target_choice

with st.spinner(f"Узел вычисляет пакет №{(st.session_state.batch_offset // batch_size) + 1}..."):
    raw_evs = fetch_gracedb_batch(batch_size, st.session_state.batch_offset)

if not raw_evs:
    st.session_state.batch_offset = 0
    st.rerun()

gwtc_raw = get_gwtc_catalog()
gwtc_names = {str(k).upper() for k in gwtc_raw.keys()} | {str(v.get("commonName", "")).upper() for v in gwtc_raw.values()}
all_candidates = [build_candidate(ev, gwtc_names) for ev in raw_evs]
st.session_state.processed_wu += len(all_candidates)

if is_super_rare_mode:
    candidates = [c for c in all_candidates if c.mass.is_super_rare]
elif is_pulsar_mode:
    candidates = [c for c in all_candidates if c.pulsar_hits or c.mass.category in ("BNS", "NSBH")] or all_candidates
else:
    candidates = all_candidates

m1, m2, m3, m4 = st.columns(4)
m1.metric("⚙️ Режим узла", "АВТО-СКАН" if st.session_state.auto_run else "ОЖИДАНИЕ")
m2.metric("📦 Пакет задач", f"№{(st.session_state.batch_offset // batch_size) + 1}")
m3.metric("🧮 Обработано сигналов", st.session_state.processed_wu)
m4.metric("💎 Отобрано в пакете", len(candidates))

if not candidates and is_super_rare_mode:
    st.warning(f"В пакете №{(st.session_state.batch_offset // batch_size) + 1} попались только обычные слияния чёрных дыр — сверхредких нейтронных звёзд нет. Нажмите **«▶️ ЗАПУСТИТЬ АВТО-УЗЕЛ»** или **«⏭ Просчитать 1 пакет вручную»**!")
else:
    rows = []
    for c in candidates:
        dt_str = datetime.fromtimestamp(c.timestamp, tz=timezone.utc).strftime("%d.%m.%Y %H:%M UTC") if c.timestamp else "—"
        dist_str = f"{c.skymap.distance_mpc * 3.26:.0f} млн св. лет" if c.skymap.distance_mpc else "вычисляется по FITS"
        psr_str = ", ".join(c.pulsar_hits) if c.pulsar_hits else "—"
        rows.append({
            "Статус": c.verdict,
            "Номер": c.source_id,
            "Когда поймали": dt_str,
            "Что произошло": c.mass.what_is_it,
            "Пульсары рядом (ATNF)": psr_str,
            "Расстояние от Земли": dist_str,
            "Вспышек ZTF": len(c.ztf_hits),
            "Рейтинг": f"{c.score}/100",
        })
    st.dataframe(rows, use_container_width=True)

st.divider()

cand = candidates[0] if candidates else all_candidates[0]
if candidates:
    sel_id = st.selectbox("Выберите событие из пакета для просмотра прикреплённых фотографий, кривых блеска и звука:", [c.source_id for c in candidates])
    cand = next(c for c in candidates if c.source_id == sel_id)

tab_info, tab_ztf, tab_audio, tab_tns = st.tabs([
    "📋 Паспорт события и Фото неба",
    "🔥 Живой сканер ZTF / Пульсары (Снимки)",
    "🔊 Реальный звук удара и Спектр LIGO",
    "📝 Бланк заявки TNS и Экспорт CSV"
])

with tab_info:
    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        st.subheader(f"{cand.source_id} — {cand.mass.what_is_it}")
        st.write(f"**Статус:** {cand.verdict}")
        st.write(f"**Пояснение:** {cand.simple_explanation}")
        st.write(f"**Вес объектов:** {cand.mass.simple_note}")
        if cand.mass.radius_km:
            st.write(f"**Горизонт событий новой ЧД:** ~{cand.mass.radius_km} км")
        if cand.mass.energy_radiated_msun:
            st.write(f"**Энергия, ушедшая в гравитационные волны:** ~{cand.mass.energy_radiated_msun} масс Солнца за доли секунды!")
        if cand.pulsar_hits:
            st.success(f"📻 **В этом секторе неба найдены радиопульсары (ATNF):** {', '.join(cand.pulsar_hits)}")
        if cand.skymap.distance_mpc:
            st.write(f"**Расстояние от Земли:** ~{cand.skymap.distance_mpc * 3.26:.0f} миллионов световых лет")
        if cand.skymap.ra is not None:
            st.write(f"**Координаты пика на небе:** RA = `{cand.skymap.ra:.4f}°`, DEC = `{cand.skymap.dec:.4f}°`")

    with c_right:
        st.markdown("**📸 Прикреплённая карта волны / Фото неба:**")
        attached = False
        if cand.skymap.skymap_png_url:
            png_b = fetch_image_bytes(cand.skymap.skymap_png_url)
            if png_b:
                st.image(png_b, caption=f"Карта вероятности LIGO ({cand.source_id})")
                attached = True
        if cand.skymap.ra is not None and cand.skymap.dec is not None:
            sky_b = get_sky_photo_bytes(cand.skymap.ra, cand.skymap.dec)
            if sky_b:
                st.image(sky_b, caption=f"Фото участка неба: RA={cand.skymap.ra:.3f}°, DEC={cand.skymap.dec:.3f}°")
                attached = True
        if not attached:
            st.info("Для этого события карта в виде широкой полосы — смотри живые снимки телескопа на второй вкладке!")

with tab_ztf:
    mode_lbl = "Пульсаров / периодических систем" if is_pulsar_mode else "новых вспышек"
    st.subheader(f"🔥 Живой сканер ZTF ({mode_lbl}) — Пакет №{st.session_state.ztf_page}")
    ztf_items = scan_ztf_by_mode(st.session_state.ztf_page, is_pulsar_mode)
    if ztf_items:
        for item in ztf_items:
            st.markdown(f"#### {'🟢 НОВЫЙ КАНДИДАТ (Нет в базах!)' if item.is_truly_new else '🟡 Сигнал ZTF'} — **{item.oid}** ({item.cls_name}, {item.prob_pct}%) • `RA={item.ra}`, `DEC={item.dec}`")
            st.write(f"**Базы VSX/ALeRCE:** {item.catalog_status} • **Профиль:** {item.symmetry_verdict}")
            if item.pulsar_nearby:
                st.write(f"**Пульсары ATNF рядом:** {', '.join(item.pulsar_nearby)}")
            if item.candid:
                b_av = f"{AVRO_STAMP}?oid={item.oid}&candid={item.candid}&format=png"
                i1 = fetch_image_bytes(f"{b_av}&type=science")
                i2 = fetch_image_bytes(f"{b_av}&type=template")
                i3 = fetch_image_bytes(f"{b_av}&type=difference")
                if i1 or i2 or i3:
                    col1, col2, col3 = st.columns(3)
                    if i1:
                        col1.image(i1, caption="1. Новый снимок (вспышка)")
                    if i2:
                        col2.image(i2, caption="2. Старое небо")
                    if i3:
                        col3.image(i3, caption="3. Разница (сигнал)")
            if item.mags_curve:
                st.line_chart(item.mags_curve, height=130)
            st.divider()
    else:
        st.info("На этой странице новых кандидатов нет — переходим к следующему пакету.")

with tab_audio:
    st.subheader("🔊 Подлинная запись гравитационной волны и Частотный спектр LIGO")
    if st.button("🎵 Загрузить и послушать реальный удар (LIGO)", type="primary"):
        with st.spinner("Скачиваю реальную запись детектора LIGO из архива GWOSC..."):
            wav_bytes, wave_arr, spec_df, msg = load_real_ligo_audio(cand.mass.category)
        if wav_bytes:
            st.success(msg)
            st.audio(wav_bytes, format="audio/wav")
            if wave_arr is not None:
                st.markdown("**📈 Осциллограмма волны (разгон перед столкновением):**")
                st.line_chart(wave_arr, height=160)
            if spec_df is not None:
                st.markdown("**📊 Частотный спектр удара (пик энергии в герцах):**")
                st.area_chart(spec_df, height=160)
        else:
            st.warning(msg)

with tab_tns:
    st.subheader("📝 Официальный бланк заявки в Transient Name Server (TNS)")
    if ztf_items:
        top_obj = ztf_items[0]
        tns_form = (
            f"Reporter: Timur Gurov\n"
            f"Internal Name: {top_obj.oid}\n"
            f"RA (deg): {top_obj.ra}\n"
            f"DEC (deg): {top_obj.dec}\n"
            f"Discovery Date (MJD): {top_obj.first_mjd}\n"
            f"Discovery Mag: {top_obj.first_mag} (Filter: {top_obj.band_filter})\n"
            f"Instrument: ZTF (Palomar 48-inch)\n"
            f"Suggested Type: {top_obj.cls_name}"
        )
        st.code(tns_form, language="text")
        export_rows = [
            {
                "ID": x.oid, "Класс": x.cls_name, "Уверенность_%": x.prob_pct,
                "RA": x.ra, "DEC": x.dec, "Новый": x.is_truly_new,
                "Статус_баз": x.catalog_status, "Профиль": x.symmetry_verdict
            }
            for x in ztf_items
        ]
        st.download_button(
            "📥 Скачать журнал кандидатов ZTF (CSV)",
            data=pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8-sig"),
            file_name="Timur_Gurov_BOINC_ZTF_Log.csv",
            mime="text/csv"
        )
    else:
        st.info("Загрузите пакет на второй вкладке, чтобы сформировать бланк заявки.")

if st.session_state.auto_run:
    found_something = (len(candidates) > 0 and is_super_rare_mode) or any(x.is_truly_new for x in ztf_items)
    if found_something:
        st.session_state.auto_run = False
        st.toast("🎉 Узел поймал интересного кандидата! Авто-поиск поставлен на паузу.")
    else:
        time.sleep(2.5)
        st.session_state.batch_offset += batch_size
        st.session_state.ztf_page += 1
        st.rerun()
