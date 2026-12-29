from __future__ import annotations

import io
import math
import re
import smtplib
import wave
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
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
    from scipy.signal import butter, sosfiltfilt
    import h5py
    AUDIO_OK = True
except Exception:
    AUDIO_OK = False

GRACEDB_BASE = "https://gracedb.ligo." + "org"
GRACEDB_SUPEREVENTS = f"{GRACEDB_BASE}/api/superevents/"
SIMBAD_TAP = "https://cds.unistra." + "fr/simbad/sim-tap/sync"
GWTC_JSON = "https://gwosc." + "org/eventapi/json/GWTC/"
ALERCE_API = "https://api.alerce." + "online/ztf/v1/objects/"

HEADERS = {
    "User-Agent": "SignalHunter-BOINC/3.0 (Timur Gurov)",
    "Accept": "application/json",
}

st.set_page_config(page_title="Timur Gurov — Einstein@Home / LIGO-ZTF Node", page_icon="🕳️", layout="wide")

st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at top right, #0a0f1d, #020408 90%);
        color: #f8fafc;
    }
    h2 {
        font-size: 1.45rem !important;
        margin-bottom: 0.2rem !important;
        color: #f8fafc !important;
    }
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.95);
        border: 1px solid #3b82f6;
        padding: 12px 16px;
        border-radius: 10px;
    }
    div[data-testid="stMetricValue"], div[data-testid="stMetricLabel"] {
        color: #f8fafc !important;
    }
    label[data-testid="stWidgetLabel"] p {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }
    button[data-baseweb="tab"] {
        color: #cbd5e1 !important;
        font-weight: 600 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #38bdf8 !important;
    }
    div.stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# ИНИЦИАЛИЗАЦИЯ ПАМЯТИ УЗЛА (КАК В BOINC / EINSTEIN@HOME)
# ============================================================================

for k, v in [
    ("batch_offset", 0),
    ("ztf_page", 1),
    ("processed_wu", 0),
    ("emailed_ids", set()),
]:
    if k not in st.session_state:
        st.session_state[k] = v

# ============================================================================
# МОДЕЛИ ДАННЫХ
# ============================================================================

@dataclass
class MassInfo:
    total_msun: Optional[float] = None
    m1_msun: Optional[float] = None
    m2_msun: Optional[float] = None
    final_msun: Optional[float] = None
    chirp_msun: Optional[float] = None
    category: str = "BBH"
    what_is_it: str = "🕳️ Слияние двух чёрных дыр"
    simple_note: str = "Тяжёлые чёрные дыры звёздной массы"
    radius_km: Optional[float] = None

@dataclass
class SkymapInfo:
    ra: Optional[float] = None
    dec: Optional[float] = None
    area90_deg2: Optional[float] = None
    distance_mpc: Optional[float] = None
    source: str = "Данные обсерватории"
    skymap_png_url: Optional[str] = None

@dataclass
class Candidate:
    source_id: str
    timestamp: float
    far_hz: Optional[float]
    snr: Optional[float]
    labels: list[str]
    skymap: SkymapInfo
    mass: MassInfo
    simbad_hits: list[dict] = field(default_factory=list)
    ztf_hits: list[dict] = field(default_factory=list)
    score: int = 0
    verdict: str = "🟡 Требует проверки"
    simple_explanation: str = ""
    in_gwtc: bool = False
    is_fallback: bool = False
    grace_url: str = ""

# ============================================================================
# СКАЧИВАНИЕ ФОТОГРАФИЙ НА СЕРВЕРЕ (ГАРАНТИРОВАННОЕ ОТОБРАЖЕНИЕ В БРАУЗЕРЕ)
# ============================================================================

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
    """Пробует скачать цветное фото участка неба по координатам из 2 независимых обсерваторий."""
    urls = [
        # 1. Официальный обзор неба Legacy Survey (SDSS/DECaLS)
        f"https://legacysurvey.org{ra}&dec={dec}&size=420&layer=ls-dr10&pixscale=0.5",
        # 2. Резервный обзор неба CDS Aladin DSS2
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
    if url.startswith("http"):
        return url
    return GRACEDB_BASE + (url if url.startswith("/") else "/" + url)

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
        return "высокая (подтверждено)"
    sec_per_event = 1.0 / far
    years = sec_per_event / (365.25 * 86400.0)
    if years >= 1000:
        return f"1 сбой за {years:,.0f} лет (очень надёжно!)"
    if years >= 1:
        return f"1 сбой за {years:.1f} лет (надёжно)"
    days = sec_per_event / 86400.0
    if days >= 1:
        return f"1 сбой за {days:.1f} дней (средне)"
    return "слабый сигнал (возможен шум)"

def extract_masses_simple(meta: dict, labels: list[str], p_astro: dict) -> MassInfo:
    m1 = to_float(deep_find(meta, ("mass_1_source", "mass1_source")))
    m2 = to_float(deep_find(meta, ("mass_2_source", "mass2_source")))
    chirp = to_float(deep_find(meta, ("chirp_mass_source", "chirp_mass")))
    final_m = to_float(deep_find(meta, ("final_mass_source", "final_mass")))
    info = MassInfo(m1_msun=m1, m2_msun=m2, final_msun=final_m, chirp_msun=chirp)

    if m1 and m2:
        info.total_msun = m1 + m2
        info.radius_km = round(2.95 * info.total_msun, 1)
        if m1 < 2.5 and m2 < 2.5:
            info.category = "BNS"
            info.what_is_it = "💫 Столкновение двух нейтронных звёзд"
        elif m1 >= 3.0 and m2 < 2.5:
            info.category = "NSBH"
            info.what_is_it = "🕳️💫 Чёрная дыра поглотила нейтронную звезду"
        else:
            info.category = "BBH"
            info.what_is_it = "🕳️ Слияние двух чёрных дыр"
        info.simple_note = f"Первая: {m1:.1f} масс Солнца, вторая: {m2:.1f} масс Солнца"
        return info

    if isinstance(p_astro, dict) and p_astro:
        bns = float(p_astro.get("BNS") or 0)
        nsbh = float(p_astro.get("NSBH") or 0)
        bbh = float(p_astro.get("BBH") or 0)
        terr = float(p_astro.get("Terrestrial") or 0)
        best_val = max(bns, nsbh, bbh, terr)
        if best_val > 0:
            if best_val == bns:
                info.category = "BNS"
                info.what_is_it = f"💫 Столкновение нейтронных звёзд ({bns*100:.0f}%)"
                info.simple_note = "Лёгкие сверхплотные объекты (1.2–2.2 массы Солнца)"
                return info
            elif best_val == nsbh:
                info.category = "NSBH"
                info.what_is_it = f"🕳️💫 Чёрная дыра + нейтронная звезда ({nsbh*100:.0f}%)"
                info.simple_note = "Чёрная дыра разорвала нейтронную звезду"
                return info
            elif best_val == bbh:
                info.category = "BBH"
                info.what_is_it = f"🕳️ Слияние двух чёрных дыр ({bbh*100:.0f}%)"
                info.simple_note = "Тяжёлые чёрные дыры звёздной массы"
                return info

    up = [l.upper() for l in labels]
    if any("BNS" in l for l in up):
        info.category = "BNS"
        info.what_is_it = "💫 Столкновение двух нейтронных звёзд"
        info.simple_note = "Лёгкие сверхплотные объекты (1.2–2.2 массы Солнца)"
    elif any("NSBH" in l for l in up):
        info.category = "NSBH"
        info.what_is_it = "🕳️💫 Чёрная дыра + нейтронная звезда"
        info.simple_note = "Чёрная дыра разорвала нейтронную звезду"
    elif chirp:
        info.category = "BNS" if chirp < 2.2 else "BBH"
        info.what_is_it = "💫 Столкновение нейтронных звёзд" if chirp < 2.2 else "🕳️ Слияние двух чёрных дыр"
        info.simple_note = f"Общий эффективный вес пары: ~{chirp:.1f} масс Солнца"
    return info

# ============================================================================
# ЧТЕНИЕ КАРТЫ НЕБА FITS (ВЫТАСКИВАЕМ КООРДИНАТЫ И РАССТОЯНИЕ ДО ЗЕМЛИ)
# ============================================================================

def uniq_to_radec(uniq_val: int) -> tuple[float, float]:
    order = max(0, (int(uniq_val).bit_length() - 3) // 2)
    nside = 1 << order
    ipix = int(uniq_val) - (1 << (2 * order + 2))

    x = 0
    y = 0
    for i in range(order):
        x |= ((ipix >> (2 * i)) & 1) << i
        y |= ((ipix >> (2 * i + 1)) & 1) << i

    face = ipix >> (2 * order)
    jrll = [2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]
    jpll = [1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7]

    jr = jrll[face] * nside - x - y - 1
    if jr < nside:
        z = 1.0 - (jr * jr) / (3.0 * nside * nside)
        nr = jr
        kshift = 0
    elif jr > 3 * nside:
        jr_s = 4 * nside - jr
        z = (jr_s * jr_s) / (3.0 * nside * nside) - 1.0
        nr = jr_s
        kshift = 0
    else:
        z = (2 * nside - jr) / (1.5 * nside)
        nr = nside
        kshift = (jr - nside) & 1

    jp = (jpll[face] * nr + x - y + 1 + kshift) // 2
    if jp > 4 * nside:
        jp -= 4 * nside
    if jp < 1:
        jp += 4 * nside

    phi = (jp - 0.5 * (kshift + 1)) * (math.pi / (2.0 * nr))
    ra = math.degrees(phi) % 360.0
    dec = math.degrees(math.asin(max(-1.0, min(1.0, z))))
    return ra, dec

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
            data = hdu.data
            hdr = hdu.header
            cm = {str(n).lower(): n for n in data.names}

            # Извлекаем дистанцию в Мпк из заголовка или колонок FITS
            dist = to_float(hdr.get("DISTMEAN"))
            if dist is None and "distmean" in cm:
                vals = np.asarray(data[cm["distmean"]], dtype=float)
                vals = vals[np.isfinite(vals) & (vals > 0)]
                if len(vals) > 0:
                    dist = float(np.median(vals))
            if dist is None and "distmu" in cm:
                mu = np.asarray(data[cm["distmu"]], dtype=float)
                mu = mu[np.isfinite(mu) & (mu > 0) & (mu < 50000)]
                if len(mu) > 0:
                    dist = float(np.median(mu))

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
                cum = 0.0
                area90 = 0.0
                for k in idx_sort:
                    cum += float(probs[k]) / tot
                    area90 += float(areas_deg2[k])
                    if cum >= 0.90:
                        break
                return {"ra": ra, "dec": dec, "area90": area90, "dist": dist}
    except Exception:
        pass
    return {}

# ============================================================================
# ПОИСК В РЕАЛЬНЫХ БАЗАХ СО СДВИГОМ ПАКЕТОВ (КАК В EINSTEIN@HOME)
# ============================================================================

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

    evs = [
        e for e in evs
        if str(e.get("superevent_id") or "").startswith("S")
        and not str(e.get("superevent_id") or "").startswith("MS")
    ]

    if not evs:
        gwtc = get_gwtc_catalog()
        sorted_items = sorted(gwtc.items(), key=lambda kv: float(kv[1].get("GPS") or 0), reverse=True)
        slice_items = sorted_items[offset : offset + limit]
        if not slice_items and sorted_items:
            slice_items = sorted_items[:limit]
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

@st.cache_data(ttl=1800, show_spinner=False)
def search_ztf_counterparts(ra: float, dec: float, radius_arcsec: float = 3600.0) -> list[dict]:
    """Ищет реальные оптические вспышки телескопа ZTF в радиусе 1 градуса от пика гравитационной волны."""
    try:
        url = f"{ALERCE_API}?ra={ra}&dec={dec}&radius={radius_arcsec}&page_size=6&order_by=lastmjd&order_mode=DESC"
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
        if r.ok:
            items = r.json().get("items", [])
            enriched = []
            for it in items[:4]:
                oid = it.get("oid", "")
                candid = None
                try:
                    dets = requests.get(f"{ALERCE_API}{oid}/detections", timeout=4).json()
                    if isinstance(dets, list) and dets:
                        candid = dets[-1].get("candid")
                except Exception:
                    pass
                it["_candid"] = candid
                enriched.append(it)
            return enriched
    except Exception:
        pass
    return []

@st.cache_data(ttl=120, show_spinner=False)
def scan_new_ztf_discoveries(page_num: int) -> list[dict]:
    found = []
    try:
        url = f"{ALERCE_API}?classifier=lc_classifier&probability=0.55&ndet=4&page={page_num}&page_size=15&order_by=firstmjd&order_mode=DESC"
        items = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15).json().get("items", [])
        for obj in items:
            oid = obj.get("oid", "")
            cls = obj.get("class", "")
            if cls in ("AGN", "QSO", "Blazar", "YSO", "Periodic", "RRL", "CEP", "E"):
                continue
            firstmjd = float(obj.get("firstmjd", 0))
            lastmjd = float(obj.get("lastmjd", 0))
            if (lastmjd - firstmjd) > 90.0:
                continue
            is_new = False
            candid = None
            try:
                xm = requests.get(f"{ALERCE_API}{oid}/xmatch", timeout=3).json()
                if isinstance(xm, list) and len(xm) == 0:
                    is_new = True
                dets = requests.get(f"{ALERCE_API}{oid}/detections", timeout=3).json()
                if isinstance(dets, list) and dets:
                    candid = dets[-1].get("candid")
            except Exception:
                pass
            ra_v = round(float(obj.get("meanra", 0)), 5)
            dec_v = round(float(obj.get("meandec", 0)), 5)
            found.append({
                "status": "🟢 НОВЫЙ КАНДИДАТ (Нет в базах)" if is_new else "🟡 Свежий сигнал ZTF",
                "oid": oid,
                "cls": cls,
                "conf": f"{round(float(obj.get('probability', 0))*100, 1)}%",
                "ndet": obj.get("ndet", 0),
                "ra": ra_v,
                "dec": dec_v,
                "candid": candid,
            })
    except Exception:
        pass
    return found

@st.cache_data(ttl=86400, show_spinner=False)
def load_real_ligo_audio(category: str) -> tuple[Optional[bytes], Optional[np.ndarray], str]:
    if not AUDIO_OK:
        return None, None, "Не установлены библиотеки scipy / h5py"

    events = get_gwtc_catalog()
    if not events:
        return None, None, "Архив звуков GWOSC временно недоступен"

    prefs = {
        "BNS": ("GW170817", "GW190425"),
        "NSBH": ("GW200115", "GW230529", "GW200105"),
        "BBH": ("GW250114", "GW150914", "GW190521"),
    }.get(category, ("GW250114", "GW150914"))

    chosen = None
    name = ""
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
        return None, None, "Нет метаданных события в GWOSC"

    inner = next(iter(ev_dict.values()))
    merger_gps = to_float(inner.get("GPS"))
    streams = [
        s for s in (inner.get("strain") or [])
        if str(s.get("format", "")).lower() == "hdf5" and int(s.get("sampling_rate") or 0) == 4096 and s.get("url")
    ]
    if not streams:
        return None, None, f"Для {name} не найдены аудиофайлы детекторов"

    streams.sort(key=lambda x: (0 if x.get("detector") == "H1" else 1, int(x.get("duration") or 9999)))
    h5_url = streams[0]["url"]
    det = streams[0].get("detector", "H1")

    try:
        resp = requests.get(h5_url, timeout=50)
        resp.raise_for_status()
        with h5py.File(io.BytesIO(resp.content), "r") as f:
            strain = np.asarray(f["strain/Strain"], dtype=float)
            fs = 4096
            gps_start = None
            for k in ("meta/GPSstart", "meta/GPS/start"):
                if k in f:
                    gps_start = float(f[k][()])
                    break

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

        wave_preview = norm[:: max(1, len(norm) // 400)]
        return buf.getvalue(), wave_preview, f"Подлинная запись {name} (детектор LIGO {det}, 6 сек. вокруг удара)"
    except Exception as exc:
        return None, None, f"Ошибка загрузки записи: {exc}"

# ============================================================================
# СБОРКА И АНАЛИЗ КАЖДОГО СОБЫТИЯ
# ============================================================================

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

        ra_v, dec_v, area_v = None, None, None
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
                params_dict = inner.get("parameters") or {}
                for p_info in params_dict.values():
                    if isinstance(p_info, dict) and ".fits" in str(p_info.get("data_url", "")).lower():
                        sm = read_skymap_fast(p_info["data_url"])
                        if sm:
                            ra_v, dec_v, area_v = sm.get("ra"), sm.get("dec"), sm.get("area90")
                            dist = sm.get("dist") or dist
                            break

        skymap = SkymapInfo(ra=ra_v, dec=dec_v, area90_deg2=area_v, distance_mpc=dist)
        ztf_hits = search_ztf_counterparts(ra_v, dec_v, radius_arcsec=3600.0) if ra_v is not None else []

        score = 55
        if snr:
            score += min(35, int(snr * 1.5))
        if dist and dist < 1200:
            score += 10

        return Candidate(
            source_id=sid,
            timestamp=ts,
            far_hz=far,
            snr=snr,
            labels=labels,
            skymap=skymap,
            mass=mass,
            ztf_hits=ztf_hits,
            score=min(100, score),
            verdict="🔵 Подтверждено наукой (каталог GWOSC / GWTC)",
            simple_explanation="Реальное столкновение, зарегистрированное детекторами LIGO / Virgo.",
            in_gwtc=True,
            is_fallback=True,
        )

    # Ветка GraceDB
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
    area_v = None
    skymap_png = None
    skymap_url = None

    # Ищем карту неба во всех файлах суперсобытия И предпочитаемого события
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

    skymap = SkymapInfo(
        ra=ra_v,
        dec=dec_v,
        area90_deg2=area_v,
        distance_mpc=dist_v,
        skymap_png_url=skymap_png
    )
    ztf_hits = search_ztf_counterparts(ra_v, dec_v, radius_arcsec=3600.0) if ra_v is not None else []

    in_gwtc = any(str(x).upper() in gwtc_names for x in (sid, pref_id) if x)
    up_labels = [l.upper() for l in labels]
    is_bad = any(x in up_labels for x in ("DQV", "INJ", "NOISE", "RETRACTED"))

    score = 25
    if far is not None and far < 1e-8:
        score += 45
    elif far is not None and far < 1e-6:
        score += 25
    if snr and snr >= 10:
        score += 15
    if not in_gwtc:
        score += 15
    if ztf_hits:
        score += 5

    if is_bad:
        verdict = "🔴 Ложная тревога / помеха"
        expl = "Детекторы пометили этот сигнал как помеху на Земле."
    elif not in_gwtc and score >= 65:
        verdict = "🟢 СВЕЖИЙ КАНДИДАТ (Требует проверки!)"
        expl = "Реальный боевой сигнал из космоса, которого ещё нет в каталоге GWTC."
    elif in_gwtc:
        verdict = "🔵 Подтверждено наукой (каталог GWTC)"
        expl = "Реальное столкновение, проверенное учёными."
    else:
        verdict = "🟡 Требует наблюдения"
        expl = "Сигнал зафиксирован, требуется дополнительная проверка."

    return Candidate(
        source_id=sid,
        timestamp=ts,
        far_hz=far,
        snr=snr,
        labels=labels,
        skymap=skymap,
        mass=mass,
        ztf_hits=ztf_hits,
        score=min(100, score),
        verdict=verdict,
        simple_explanation=expl,
        in_gwtc=in_gwtc,
        is_fallback=bool(se.get("_fb")),
    )

# ============================================================================
# ГЛАВНЫЙ ЭКРАН (РАСПРЕДЕЛЁННЫЙ УЗЕЛ EINSTEIN@HOME / BOINC)
# ============================================================================

st.header("🕳️ Узел вычислений LIGO / ZTF (Einstein@Home Mode) — Timur Gurov")
st.caption("Пакетная обработка реальных сигналов гравитационных волн и оптических снимков телескопа ZTF со сдвигом блоков данных")

with st.sidebar:
    st.header("⚙️ Панель задач BOINC / Узла")
    target_choice = st.radio(
        "Фильтр типа объектов:",
        [
            "🌌 Все (Чёрные дыры + Нейтронные звёзды)",
            "🕳️ Только Чёрные дыры",
            "💫 Только Нейтронные звёзды / Килоновые"
        ]
    )
    batch_size = st.slider("Размер пакета задач (Workunit):", 4, 15, 6)
    st.divider()
    st.write(f"**Текущий пакет LIGO:** №{(st.session_state.batch_offset // batch_size) + 1}")
    st.write(f"**Текущий пакет ZTF:** страница №{st.session_state.ztf_page}")
    st.write(f"**Всего обработано сигналов:** {st.session_state.processed_wu}")
    if st.button("⏮ Вернуться в начало (Пакет №1)", use_container_width=True):
        st.session_state.batch_offset = 0
        st.session_state.ztf_page = 1
        st.rerun()

col_next, col_info = st.columns([1.4, 2.6])
if col_next.button("🚀 ЗАГРУЗИТЬ И ПРОСЧИТАТЬ СЛЕДУЮЩИЙ ПАКЕТ (НОВОЕ)", type="primary", use_container_width=True):
    st.session_state.batch_offset += batch_size
    st.session_state.ztf_page += 1
    st.rerun()

col_info.info("💡 Нажимайте **«🚀 ЗАГРУЗИТЬ И ПРОСЧИТАТЬ СЛЕДУЮЩИЙ ПАКЕТ»**, чтобы узел скачивал новые порции событий из глубины базы LIGO и свежие страницы снимков телескопа ZTF (как в Einstein@Home).")

with st.spinner(f"Вычисляю пакет задач LIGO (сдвиг {st.session_state.batch_offset}) и скачиваю снимки неба..."):
    raw_evs = fetch_gracedb_batch(batch_size, st.session_state.batch_offset)

if not raw_evs:
    st.warning("Достигнут конец доступного списка — возвращаюсь к пакету №1.")
    st.session_state.batch_offset = 0
    st.rerun()

gwtc_raw = get_gwtc_catalog()
gwtc_names = {str(k).upper() for k in gwtc_raw.keys()} | {str(v.get("commonName", "")).upper() for v in gwtc_raw.values()}

all_candidates: list[Candidate] = []
bar = st.progress(0, text="Обработка Workunit: декодирование карт неба FITS и поиск вспышек ZTF...")
for i, ev in enumerate(raw_evs):
    c = build_candidate(ev, gwtc_names)
    all_candidates.append(c)
    bar.progress((i + 1) / len(raw_evs))
bar.empty()
st.session_state.processed_wu += len(all_candidates)

if "Только Чёрные дыры" in target_choice:
    candidates = [c for c in all_candidates if c.mass.category == "BBH"]
elif "Только Нейтронные" in target_choice:
    candidates = [c for c in all_candidates if c.mass.category in ("BNS", "NSBH")]
else:
    candidates = all_candidates

if not candidates:
    st.warning("В этом пакете задач объектов выбранного типа не оказалось — нажмите **«🚀 ЗАГРУЗИТЬ И ПРОСЧИТАТЬ СЛЕДУЮЩИЙ ПАКЕТ»** или выберите «🌌 Все».")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
fresh_cnt = sum(1 for c in candidates if "СВЕЖИЙ" in c.verdict)
ztf_cnt = sum(len(c.ztf_hits) for c in candidates)
m1.metric("📦 Пакет задач (Workunit)", f"№{(st.session_state.batch_offset // batch_size) + 1}")
m2.metric("🟢 Свежих кандидатов", fresh_cnt)
m3.metric("🔭 Вспышек ZTF в зоне удара", ztf_cnt)
m4.metric("🧮 Обработано за сессию", st.session_state.processed_wu)

rows = []
for c in candidates:
    dt_str = datetime.fromtimestamp(c.timestamp, tz=timezone.utc).strftime("%d.%m.%Y %H:%M UTC") if c.timestamp else "—"
    dist_str = f"{c.skymap.distance_mpc * 3.26:.0f} млн св. лет" if c.skymap.distance_mpc else "вычисляется по FITS"
    rows.append({
        "Статус": c.verdict,
        "Номер": c.source_id,
        "Когда поймали": dt_str,
        "Что столкнулось": c.mass.what_is_it,
        "Мощность (SNR)": f"{c.snr:.1f}" if c.snr else "—",
        "Надёжность сигнала": format_far_human(c.far_hz),
        "Расстояние от Земли": dist_str,
        "Вспышек ZTF рядом": len(c.ztf_hits),
        "Рейтинг": f"{c.score}/100",
    })

st.dataframe(rows, use_container_width=True)

st.divider()

sel_id = st.selectbox("Выберите событие из пакета, чтобы увидеть встроенные фотографии неба и послушать звук:", [c.source_id for c in candidates])
cand = next(c for c in candidates if c.source_id == sel_id)

tab_info, tab_ztf, tab_new_objects, tab_audio = st.tabs([
    "📋 Паспорт столкновения и Фото неба",
    "🔭 Фото вспышек ZTF в зоне удара",
    "🔥 Поток новых объектов ZTF (Снимки)",
    "🔊 Реальный звук детектора LIGO"
])

with tab_info:
    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        st.subheader(f"{cand.source_id} — {cand.mass.what_is_it}")
        st.write(f"**Итог:** {cand.verdict} — {cand.simple_explanation}")
        st.write(f"**Детали веса:** {cand.mass.simple_note}")
        if cand.snr:
            st.write(f"**Мощность сигнала (SNR):** {cand.snr:.1f} (чем больше 10 — тем сильнее удар)")
        if cand.mass.radius_km:
            st.write(f"**Размер горизонта событий образовавшейся чёрной дыры:** ~{cand.mass.radius_km} км")
        if cand.skymap.distance_mpc:
            st.write(f"**Расстояние от Земли:** ~{cand.skymap.distance_mpc:.0f} Мпк (примерно **{cand.skymap.distance_mpc * 3.26:.0f} миллионов световых лет**)")
        if cand.skymap.ra is not None:
            st.write(f"**Координаты пика на небе:** RA = `{cand.skymap.ra:.4f}°`, DEC = `{cand.skymap.dec:.4f}°`")

    with c_right:
        st.markdown("**📸 Встроенная карта волны / Фото участка неба:**")
        photo_attached = False

        # 1. Пробуем прикрепить официальную карту вероятности LIGO (bayestar.png / bilby.png)
        if cand.skymap.skymap_png_url:
            png_bytes = fetch_image_bytes(cand.skymap.skymap_png_url)
            if png_bytes:
                st.image(png_bytes, caption=f"Карта вероятности прилёта волны LIGO ({cand.source_id})")
                photo_attached = True

        # 2. Прикрепляем реальный снимок неба с обзора Legacy Survey / DSS2 по координатам события
        if cand.skymap.ra is not None and cand.skymap.dec is not None:
            sky_bytes = get_sky_photo_bytes(cand.skymap.ra, cand.skymap.dec)
            if sky_bytes:
                st.image(sky_bytes, caption=f"Фото участка неба в точке удара: RA={cand.skymap.ra:.3f}°, DEC={cand.skymap.dec:.3f}°")
                photo_attached = True

        if not photo_attached:
            st.info("Для этого события карта неба ещё обрабатывается — откройте вкладку «🔥 Поток новых объектов ZTF (Снимки)», там прикреплены свежие кадры телескопа.")

    st.divider()
    with st.expander("🧭 Как самому проверить этот сигнал на новизну (пошаговая инструкция)", expanded=True):
        st.markdown(
            f"**Шаг 1. Проверь метки надёжности в LIGO:**\n"
            f"* Метки этого события: **`{', '.join(cand.labels) if cand.labels else 'подтверждено каталогом'}`**.\n"
            f"* Наличие **`ADVOK`** или **`GWTC`** означает, что это реальный сигнал из космоса.\n\n"
            f"**Шаг 2. Посмотри на прикреплённые фотографии телескопа ZTF (вкладки №2 и №3 сверху):**\n"
            f"* На третьем сером снимке (*Разница*) у настоящего нового объекта строго в центре стоит ровный белый круглый шарик без чёрной тени сбоку.\n\n"
            f"**Шаг 3. Убедись, что объект ещё никем не оформлен:**\n"
            f"* Проверь координаты в реестре **TNS** (`wis-tns.org`) и каталоге звёзд **AAVSO VSX** (`vsx.aavso.org`). Если в обоих местах пусто — объект действительно новый!"
        )

with tab_ztf:
    st.subheader("🔭 Фотографии вспышек телескопа ZTF в зоне прилёта волны")
    if cand.ztf_hits:
        for z in cand.ztf_hits:
            oid = z.get("oid", "")
            cls_z = z.get("class", "неизвестно")
            prob_z = round(float(z.get("probability", 0)) * 100, 1)
            ra_z = round(float(z.get("meanra", 0)), 5)
            dec_z = round(float(z.get("meandec", 0)), 5)
            candid_z = z.get("_candid")

            st.markdown(f"### Объект **{oid}** — {cls_z} (уверенность {prob_z}%) • `RA={ra_z}`, `DEC={dec_z}`")
            if candid_z:
                base_av = "https://avro.alerce." + f"online/get_stamp?oid={oid}&candid={candid_z}&format=png"
                b1 = fetch_image_bytes(f"{base_av}&type=science")
                b2 = fetch_image_bytes(f"{base_av}&type=template")
                b3 = fetch_image_bytes(f"{base_av}&type=difference")
                if b1 or b2 or b3:
                    p1, p2, p3 = st.columns(3)
                    if b1:
                        p1.image(b1, caption="1. Новый снимок (вспышка)")
                    if b2:
                        p2.image(b2, caption="2. Старый снимок (до вспышки)")
                    if b3:
                        p3.image(b3, caption="3. Разница (чистый сигнал)")
            st.divider()
    else:
        st.info("В этом квадрате неба вспышек ZTF не найдено. Переключитесь на третью вкладку «🔥 Поток новых объектов ZTF (Снимки)» или загрузите следующий пакет задач.")

with tab_new_objects:
    st.subheader(f"🔥 Поток новых объектов телескопа ZTF — Пакет №{st.session_state.ztf_page}")
    st.caption("При каждом нажатии кнопки «🚀 ЗАГРУЗИТЬ И ПРОСЧИТАТЬ СЛЕДУЮЩИЙ ПАКЕТ» программа загружает следующую страницу кадров телескопа ZTF и сразу прикрепляет 3 реальные фотографии каждого кандидата:")
    new_ztf = scan_new_ztf_discoveries(st.session_state.ztf_page)
    if new_ztf:
        for item in new_ztf:
            st.markdown(f"#### {item['status']} — **{item['oid']}** ({item['cls']}, уверенность {item['conf']}, снимков: {item['ndet']}) • `RA={item['ra']}`, `DEC={item['dec']}`")
            if item.get("candid"):
                b_av = "https://avro.alerce." + f"online/get_stamp?oid={item['oid']}&candid={item['candid']}&format=png"
                img1 = fetch_image_bytes(f"{b_av}&type=science")
                img2 = fetch_image_bytes(f"{b_av}&type=template")
                img3 = fetch_image_bytes(f"{b_av}&type=difference")
                if img1 or img2 or img3:
                    c1, c2, c3 = st.columns(3)
                    if img1:
                        c1.image(img1, caption="1. Новый снимок (вспышка)")
                    if img2:
                        c2.image(img2, caption="2. Старое небо")
                    if img3:
                        c3.image(img3, caption="3. Разница (чистый сигнал)")
            st.divider()
    else:
        st.info("На этой странице новых кандидатов не нашлось — нажмите «🚀 ЗАГРУЗИТЬ И ПРОСЧИТАТЬ СЛЕДУЮЩИЙ ПАКЕТ» для перехода к следующей порции.")

with tab_audio:
    st.subheader("🔊 Подлинная запись гравитационной волны с детектора LIGO")
    st.caption("Нажмите кнопку ниже — программа скачает реальный файл замеров лазерного детектора LIGO из каталога GWOSC, очистит его от шума Земли и покажет график самой волны и плеер.")

    if st.button("🎵 Загрузить и послушать реальный удар (LIGO)", type="primary"):
        with st.spinner("Скачиваю реальную запись колебаний пространства-времени из архива LIGO..."):
            wav_bytes, wave_arr, msg = load_real_ligo_audio(cand.mass.category)
        if wav_bytes:
            st.success(msg)
            st.audio(wav_bytes, format="audio/wav")
            if wave_arr is not None:
                st.markdown("**📈 График звуковой волны (видно, как разгоняется сигнал перед ударом):**")
                st.line_chart(wave_arr, height=180)
        else:
            st.warning(msg)
