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
    "User-Agent": "SignalHunter/2.4 (Timur Gurov)",
    "Accept": "application/json",
}

st.set_page_config(page_title="Timur Gurov — Радар ЧД и НЗ", page_icon="🕳️", layout="wide")

st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at top right, #0b132b, #03060c 85%);
        color: #f8fafc;
    }
    h2 {
        font-size: 1.55rem !important;
        margin-bottom: 0.2rem !important;
        color: #f8fafc !important;
    }
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.92);
        border: 1px solid #2563eb;
        padding: 12px 16px;
        border-radius: 12px;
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
        border-radius: 10px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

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
    what_is_it: str = "🕳️ Слияние компактных объектов"
    simple_note: str = "Точный вес уточняется по форме волны"
    radius_km: Optional[float] = None

@dataclass
class SkymapInfo:
    ra: Optional[float] = None
    dec: Optional[float] = None
    area90_deg2: Optional[float] = None
    distance_mpc: Optional[float] = None
    source: str = "Карта неба ещё строится"
    skymap_url: Optional[str] = None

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
    verdict: str = "🟡 Идёт проверка"
    simple_explanation: str = ""
    in_gwtc: bool = False
    is_fallback: bool = False
    grace_url: str = ""

# ============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================================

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
        return "нет данных"
    sec_per_event = 1.0 / far
    years = sec_per_event / (365.25 * 86400.0)
    if years >= 1000:
        return f"1 сбой за {years:,.0f} лет (очень надёжно!)"
    if years >= 1:
        return f"1 сбой за {years:.1f} лет (надёжно)"
    days = sec_per_event / 86400.0
    if days >= 1:
        return f"1 сбой за {days:.1f} дней (средне)"
    return "частые помехи (слабый сигнал)"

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
            info.what_is_it = "💫 Столкновение двух нейтронных звёзд"
        elif m1 >= 3.0 and m2 < 2.5:
            info.what_is_it = "🕳️💫 Чёрная дыра поглотила нейтронную звезду"
        else:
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
                info.what_is_it = f"💫 Столкновение нейтронных звёзд ({bns*100:.0f}%)"
                info.simple_note = "Лёгкие сверхплотные объекты (1.2–2.2 массы Солнца каждый)"
                return info
            elif best_val == nsbh:
                info.what_is_it = f"🕳️💫 Чёрная дыра + нейтронная звезда ({nsbh*100:.0f}%)"
                info.simple_note = "Чёрная дыра разорвала нейтронную звезду"
                return info
            elif best_val == bbh:
                info.what_is_it = f"🕳️ Слияние двух чёрных дыр ({bbh*100:.0f}%)"
                info.simple_note = "Тяжёлые чёрные дыры звёздной массы"
                return info
            elif best_val == terr:
                info.what_is_it = f"⚠️ Земная помеха / шум ({terr*100:.0f}%)"
                info.simple_note = "Детекторы считают, что это вибрация на Земле, а не космос"
                return info

    up = [l.upper() for l in labels]
    if any("BNS" in l for l in up):
        info.what_is_it = "💫 Столкновение двух нейтронных звёзд"
        info.simple_note = "Лёгкие сверхплотные объекты (1.2–2.2 массы Солнца)"
    elif any("NSBH" in l for l in up):
        info.what_is_it = "🕳️💫 Чёрная дыра + нейтронная звезда"
        info.simple_note = "Чёрная дыра разорвала нейтронную звезду"
    elif any("BBH" in l for l in up):
        info.what_is_it = "🕳️ Слияние двух чёрных дыр"
        info.simple_note = "Тяжёлые чёрные дыры (точный вес уточняется учёными)"
    elif chirp:
        info.what_is_it = "🕳️ Слияние компактных объектов"
        info.simple_note = f"Общий эффективный вес пары: ~{chirp:.1f} масс Солнца"
    return info

# ============================================================================
# ЧТЕНИЕ КАРТЫ НЕБА (БЕЗ ТЯЖЁЛОГО HEALPY)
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
    if not SKYMAP_OK:
        return {"error": "Библиотека astropy не установлена"}
    try:
        r = requests.get(url, timeout=45, headers={"User-Agent": HEADERS["User-Agent"]})
        r.raise_for_status()
        with fits.open(io.BytesIO(r.content)) as hdul:
            hdu = next((h for h in hdul if h.data is not None and getattr(h.data, "names", None)), None)
            if hdu is None:
                return {"error": "Пустой файл карты неба"}
            data = hdu.data
            cm = {str(n).lower(): n for n in data.names}
            dist = float(np.median(data[cm["distmean"]])) if "distmean" in cm else None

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
                return {"ra": ra, "dec": dec, "area90": area90, "dist": dist, "src": "Карта неба LIGO"}
            return {"error": "Нестандартный формат карты"}
    except Exception as exc:
        return {"error": f"Не удалось прочитать карту: {exc}"}

# ============================================================================
# ПОИСК В РЕАЛЬНЫХ БАЗАХ: GRACEDB (ТОЛЬКО БОЕВЫЕ), SIMBAD, ZTF, GWOSC
# ============================================================================

def get_json(url: Optional[str], timeout: int = 20) -> dict:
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
def fetch_gracedb_events(hours: int, limit: int) -> list[dict]:
    evs = []
    # 1. Пробуем официальный фильтр боевых событий GraceDB: category: Production
    try:
        r = requests.get(
            GRACEDB_SUPEREVENTS,
            params={"format": "json", "count": 50, "query": "category: Production"},
            headers=HEADERS,
            timeout=20
        )
        if r.ok:
            evs = r.json().get("superevents", [])
    except Exception:
        pass

    # 2. Если ответ пустой — забираем общий поток без query и отфильтровываем тесты MS...
    if not evs:
        try:
            r = requests.get(GRACEDB_SUPEREVENTS, params={"format": "json", "count": 100}, headers=HEADERS, timeout=20)
            if r.ok:
                evs = r.json().get("superevents", [])
        except Exception:
            pass

    evs = [
        e for e in evs
        if str(e.get("superevent_id") or "").startswith("S")
        and not str(e.get("superevent_id") or "").startswith("MS")
    ]

    # 3. Резервный канал: если на GraceDB сейчас плановый перерыв (одни муляжи MS), берём реальные слияния из GWOSC
    if not evs:
        gwtc = get_gwtc_catalog()
        for k, v in list(gwtc.items())[:limit]:
            gps = float(v.get("GPS") or 0)
            # Перевод времени GPS в Unix timestamp (разница 315964800 сек минус 18 високосных секунд)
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

    evs_sorted = sorted(evs, key=lambda x: x["_ts"], reverse=True)
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).timestamp()
    fresh = [e for e in evs_sorted if e["_ts"] >= cutoff]
    if fresh:
        return fresh[:limit]

    fb = evs_sorted[:limit]
    for e in fb:
        e["_fb"] = True
    return fb

@st.cache_data(ttl=3600, show_spinner=False)
def search_simbad_galaxies(ra: float, dec: float, rad_arcsec: float) -> list[dict]:
    r_deg = rad_arcsec / 3600.0
    q = (
        f"SELECT TOP 25 main_id, ra, dec, otype FROM basic "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {r_deg})) = 1"
    )
    try:
        r = requests.get(SIMBAD_TAP, params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q}, timeout=20)
        if r.ok:
            d = r.json()
            cols = [c["name"] for c in d.get("metadata", [])]
            return [dict(zip(cols, row)) for row in d.get("data", [])]
    except Exception:
        pass
    return []

@st.cache_data(ttl=1800, show_spinner=False)
def search_ztf_counterparts(ra: float, dec: float, radius_arcsec: float = 180.0) -> list[dict]:
    try:
        url = f"{ALERCE_API}?ra={ra}&dec={dec}&radius={radius_arcsec}&page_size=10&order_by=lastmjd&order_mode=DESC"
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        if r.ok:
            return r.json().get("items", [])
    except Exception:
        pass
    return []

@st.cache_data(ttl=120, show_spinner=False)
def scan_new_ztf_discoveries() -> list[dict]:
    found = []
    try:
        url = f"{ALERCE_API}?classifier=lc_classifier&probability=0.55&ndet=4&page=1&page_size=25&order_by=firstmjd&order_mode=DESC"
        items = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20).json().get("items", [])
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
            try:
                xm = requests.get(f"{ALERCE_API}{oid}/xmatch", timeout=4).json()
                if isinstance(xm, list) and len(xm) == 0:
                    is_new = True
            except Exception:
                pass
            ra_v = round(float(obj.get("meanra", 0)), 5)
            dec_v = round(float(obj.get("meandec", 0)), 5)
            found.append({
                "Статус": "🟢 НОВЫЙ КАНДИДАТ (Нет в базах)" if is_new else "🟡 Сигнал ZTF",
                "Код объекта": oid,
                "Что вспыхнуло": cls,
                "Уверенность": f"{round(float(obj.get('probability', 0))*100, 1)}%",
                "Снимков": obj.get("ndet", 0),
                "RA": ra_v,
                "DEC": dec_v,
                "ALeRCE": "https://alerce." + f"online/object/{oid}",
                "TNS": "https://www.wis-tns." + f"org/search?ra={ra_v}&decl={dec_v}&radius=5&coords_unit=arcsec"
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

def send_alert_email(to_addr: str, cand: Candidate):
    if not to_addr or "@" not in to_addr:
        return
    try:
        user = st.secrets.get("EMAIL_USER", "")
        pwd = st.secrets.get("EMAIL_PASS", "")
        if not user or not pwd:
            return
        body = (
            f"Пойман новый кандидат от гравитационных детекторов LIGO/Virgo!\n\n"
            f"Номер события: {cand.source_id}\n"
            f"Что произошло: {cand.mass.what_is_it}\n"
            f"Надёжность: {format_far_human(cand.far_hz)}\n"
            f"Координаты неба: RA={cand.skymap.ra}, DEC={cand.skymap.dec}\n"
            f"Вспышек ZTF рядом: {len(cand.ztf_hits)}\n"
            f"Ссылка на карточку LIGO: {cand.grace_url}\n"
        )
        msg = MIMEText(body, "plain", "utf-8")
        msg["Subject"] = f"🕳️ НОВЫЙ СИГНАЛ LIGO: {cand.source_id}"
        msg["From"] = user
        msg["To"] = to_addr
        with smtplib.SMTP_SSL("smtp.gmail." + "com", 465, timeout=8) as s:
            s.login(user, pwd)
            s.send_message(msg)
    except Exception:
        pass

# ============================================================================
# СБОРКА И АНАЛИЗ КАЖДОГО СОБЫТИЯ
# ============================================================================

def build_candidate(se: dict, simbad_rad: float, gwtc_names: set[str]) -> Candidate:
    sid = se.get("superevent_id") or se.get("graceid") or "unknown"
    ts = se.get("_ts") or parse_ts(se.get("created"))

    # Если объект пришёл из резервного каталога GWOSC (когда в GraceDB перерыв)
    if "_gwtc_item" in se:
        gitem = se["_gwtc_item"]
        far = to_float(se.get("far"))
        snr = to_float(gitem.get("network_matched_filter_snr"))
        labels = list(se.get("labels") or [])
        mass = extract_masses_simple(gitem, labels, {})
        dist = to_float(gitem.get("luminosity_distance"))
        skymap = SkymapInfo(distance_mpc=dist, source="Координаты в расширенном FITS-файле GWOSC")
        gw_url = "https://gwosc." + f"org/eventapi/html/GWTC/{sid}/"
        return Candidate(
            source_id=sid,
            timestamp=ts,
            far_hz=far,
            snr=snr,
            labels=labels,
            skymap=skymap,
            mass=mass,
            score=85,
            verdict="🔵 Подтверждено наукой (каталог GWOSC / GWTC)",
            simple_explanation="Реальное столкновение, зарегистрированное детекторами LIGO / Virgo.",
            in_gwtc=True,
            is_fallback=True,
            grace_url=gw_url,
        )

    grace_url = f"{GRACEDB_BASE}/superevents/{sid}/view/"
    se_links = se.get("links") or {}
    se_data = get_json(se_links.get("self") or f"{GRACEDB_SUPEREVENTS}{sid}/") or se
    labels = list(se_data.get("labels") or se.get("labels") or [])
    pref_id = se_data.get("preferred_event") or se.get("preferred_event")
    pref_url = (se_data.get("links") or {}).get("preferred_event") or (f"{GRACEDB_BASE}/api/events/{pref_id}/" if pref_id else None)
    ev_data = get_json(pref_url) if pref_url else {}

    far = to_float(se_data.get("far") or ev_data.get("far"))
    snr = to_float(deep_find(ev_data, ("snr", "network_snr")))

    p_astro = {}
    if pref_url:
        p_astro = get_json(pref_url.rstrip("/") + "/files/p_astro.json", timeout=8)

    mass = extract_masses_simple({"se": se_data, "ev": ev_data}, labels, p_astro)

    skymap_url = None
    for d in (ev_data, se_data):
        links = d.get("links") or {}
        if links.get("skymap_fits"):
            skymap_url = abs_url(links["skymap_fits"])
            break

    if not skymap_url and pref_url:
        f_json = get_json(pref_url.rstrip("/") + "/files/")
        if isinstance(f_json, dict):
            for fname in f_json.keys():
                if "bayestar" in fname.lower() and ".fits" in fname.lower():
                    skymap_url = pref_url.rstrip("/") + "/files/" + fname
                    break

    skymap = SkymapInfo(skymap_url=skymap_url)
    if skymap_url:
        sm = read_skymap_fast(skymap_url)
        if "error" not in sm:
            skymap.ra = sm["ra"]
            skymap.dec = sm["dec"]
            skymap.area90_deg2 = sm["area90"]
            skymap.distance_mpc = sm["dist"]
            skymap.source = sm["src"]
        else:
            skymap.source = sm["error"]

    simbad_hits = search_simbad_galaxies(skymap.ra, skymap.dec, simbad_rad) if skymap.ra is not None else []
    ztf_hits = search_ztf_counterparts(skymap.ra, skymap.dec, radius_arcsec=180.0) if skymap.ra is not None else []

    in_gwtc = any(str(x).upper() in gwtc_names for x in (sid, pref_id) if x)
    up_labels = [l.upper() for l in labels]
    is_bad = any(x in up_labels for x in ("DQV", "INJ", "NOISE", "RETRACTED")) or "помеха" in mass.what_is_it

    score = 0
    if far is not None and far < 1e-8:
        score += 45
    elif far is not None and far < 1e-6:
        score += 25
    if skymap.area90_deg2 and skymap.area90_deg2 < 150:
        score += 20
    if not in_gwtc:
        score += 20
    if ztf_hits:
        score += 15

    if is_bad:
        verdict = "🔴 Ложная тревога / помеха (отбраковано)"
        expl = "Детекторы пометили этот сигнал как техническую помеху на Земле."
    elif not in_gwtc and score >= 65:
        verdict = "🟢 СВЕЖИЙ КАНДИДАТ (Требует проверки!)"
        expl = "Реальный боевой сигнал из космоса, которого ещё нет в итоговом каталоге GWTC."
    elif in_gwtc:
        verdict = "🔵 Подтверждено наукой (есть в каталоге GWTC)"
        expl = "Это реальное столкновение чёрных дыр или нейтронных звёзд, уже проверенное учёными."
    else:
        verdict = "🟡 Требует наблюдения"
        expl = "Боевой сигнал зафиксирован, но точность координат или мощность требуют дополнительной проверки."

    return Candidate(
        source_id=sid,
        timestamp=ts,
        far_hz=far,
        snr=snr,
        labels=labels,
        skymap=skymap,
        mass=mass,
        simbad_hits=simbad_hits,
        ztf_hits=ztf_hits,
        score=min(100, score),
        verdict=verdict,
        simple_explanation=expl,
        in_gwtc=in_gwtc,
        is_fallback=bool(se.get("_fb")),
        grace_url=grace_url,
    )

# ============================================================================
# ГЛАВНЫЙ ЭКРАН
# ============================================================================

st.header("🕳️ Радар Чёрных Дыр и Нейтронных Звёзд — Timur Gurov")
st.caption("Только реальные боевые сигналы LIGO / Virgo (без муляжей MS) • Поиск вспышек телескопа ZTF • Реальный звук столкновений")

if "emailed_ids" not in st.session_state:
    st.session_state.emailed_ids = set()

with st.sidebar:
    st.header("⚙️ Настройки поиска")
    hours_back = st.slider("За сколько часов искать сигналы LIGO:", 6, 720, 72)
    max_events = st.slider("Сколько событий загрузить:", 3, 20, 8)
    simbad_rad = st.slider("Радиус поиска галактик рядом (угл. сек.):", 15, 300, 90)
    st.divider()
    st.subheader("📧 Уведомления на почту")
    email_to = st.text_input("Ваш Gmail для свежих открытий:", placeholder="name@gmail.com")
    st.caption("Письмо придёт само, если появится 🟢 СВЕЖИЙ КАНДИДАТ.")

col_b1, col_b2 = st.columns([1, 3])
if col_b1.button("🔄 Обновить поток из космоса", type="primary", use_container_width=True):
    fetch_gracedb_events.clear()
    scan_new_ztf_discoveries.clear()

with st.spinner("Загружаю реальные боевые сигналы LIGO / Virgo и данные телескопа ZTF..."):
    raw_evs = fetch_gracedb_events(hours_back, max_events)

if not raw_evs:
    st.warning("Не удалось получить данные от LIGO. Нажмите кнопку обновления через пару секунд.")
    st.stop()

gwtc_raw = get_gwtc_catalog()
gwtc_names = {str(k).upper() for k in gwtc_raw.keys()} | {str(v.get("commonName", "")).upper() for v in gwtc_raw.values()}

candidates: list[Candidate] = []
bar = st.progress(0, text="Расшифровываю сигналы и карты неба...")
for i, ev in enumerate(raw_evs):
    c = build_candidate(ev, simbad_rad, gwtc_names)
    candidates.append(c)
    if "СВЕЖИЙ КАНДИДАТ" in c.verdict and c.source_id not in st.session_state.emailed_ids:
        send_alert_email(email_to, c)
        st.session_state.emailed_ids.add(c.source_id)
    bar.progress((i + 1) / len(raw_evs))
bar.empty()

m1, m2, m3, m4 = st.columns(4)
fresh_cnt = sum(1 for c in candidates if "СВЕЖИЙ" in c.verdict)
ztf_cnt = sum(len(c.ztf_hits) for c in candidates)
m1.metric("📡 Боевых событий LIGO", len(candidates))
m2.metric("🟢 Свежих кандидатов LIGO", fresh_cnt)
m3.metric("🔭 Вспышек ZTF в зоне удара", ztf_cnt)
m4.metric("🛰️ Режим потока LIGO", "Архив реальных слияний" if candidates[0].is_fallback else "Живой эфир!")

if candidates[0].is_fallback:
    st.info(f"За последние {hours_back} ч. новых боевых волн в GraceDB не было (сейчас детекторы на профилактике) — показаны последние подтверждённые слияния чёрных дыр и нейтронных звёзд из каталога LIGO.")

rows = []
for c in candidates:
    dt_str = datetime.fromtimestamp(c.timestamp, tz=timezone.utc).strftime("%d.%m.%Y %H:%M UTC") if c.timestamp else "—"
    dist_str = f"{c.skymap.distance_mpc * 3.26:.0f} млн св. лет" if c.skymap.distance_mpc else "уточняется"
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

sel_id = st.selectbox("Выберите событие из списка, чтобы изучить детали, инструкцию проверки и послушать звук:", [c.source_id for c in candidates])
cand = next(c for c in candidates if c.source_id == sel_id)

tab_info, tab_ztf, tab_new_objects, tab_audio = st.tabs([
    "📋 Паспорт столкновения и Как проверить",
    "🔭 Вспышки ZTF в зоне удара LIGO",
    "🔥 Поиск новых объектов (Живой поток ZTF)",
    "🔊 Реальный звук детектора LIGO"
])

with tab_info:
    c_left, c_right = st.columns([1.3, 1])
    with c_left:
        st.subheader(f"{cand.source_id} — {cand.mass.what_is_it}")
        st.write(f"**Итог:** {cand.verdict} — {cand.simple_explanation}")
        st.write(f"**Детали веса:** {cand.mass.simple_note}")
        if cand.snr:
            st.write(f"**Мощность сигнала (SNR):** {cand.snr:.1f} (чем больше 10 — тем сильнее удар)")
        if cand.mass.radius_km:
            st.write(f"**Размер горизонта событий образовавшейся чёрной дыры:** ~{cand.mass.radius_km} км")
        if cand.skymap.distance_mpc:
            st.write(f"**Дальность:** ~{cand.skymap.distance_mpc:.0f} Мпк (примерно **{cand.skymap.distance_mpc * 3.26:.0f} миллионов световых лет** от Земли)")
        st.markdown(f"🔗 [Открыть официальную карточку события]({cand.grace_url})")

    with c_right:
        st.markdown("**🗺️ Координаты на небе:**")
        if cand.skymap.ra is not None:
            st.write(f"Точка пика вероятности: **RA = `{cand.skymap.ra:.4f}°`**, **DEC = `{cand.skymap.dec:.4f}°`**")
            if cand.skymap.area90_deg2:
                st.write(f"Размер области поиска: **{cand.skymap.area90_deg2:.0f} кв. градусов**")
            map_df = pd.DataFrame({"RA (градусы)": [cand.skymap.ra], "DEC (градусы)": [cand.skymap.dec]})
            st.scatter_chart(map_df, x="RA (градусы)", y="DEC (градусы)", height=180)
        else:
            st.info(cand.skymap.source)

        if cand.simbad_hits:
            st.markdown(f"**🌌 Ближайшие галактики и объекты в этой точке (SIMBAD: {len(cand.simbad_hits)}):**")
            st.dataframe(cand.simbad_hits[:5], use_container_width=True)

    st.divider()
    with st.expander("🧭 Как самому проверить этот сигнал на новизну (пошаговая инструкция)", expanded=True):
        st.markdown(
            f"**Шаг 1. Проверь метки надёжности в LIGO:**\n"
            f"* Текущие метки этого события: **`{', '.join(cand.labels) if cand.labels else 'нет меток'}`**.\n"
            f"* Если есть зелёная метка **`ADVOK`** (учёные подтвердили качество) и **НЕТ** красной метки **`DQV`** или **`RETRACTED`** (отмена) — сигнал настоящий.\n\n"
            f"**Шаг 2. Проверь, вспыхнуло ли что-то в телескопе ZTF (вторая вкладка сверху):**\n"
            f"* Открой соседнюю вкладку **«🔭 Вспышки ZTF в зоне удара LIGO»**.\n"
            f"* Если там появилась строчка со вспышкой, нажми на ссылку **«Карточка ALeRCE»** и посмотри на правый серый снимок (*Difference*): в самом центре должна быть ровная белая точка без чёрной тени сбоку.\n\n"
            f"**Шаг 3. Убедись, что объект ещё никем не оформлен (проверка базы TNS):**\n"
            f"* Нажми на ссылку **«Поиск в TNS»** (или перейди на третью вкладку **«🔥 Поиск новых объектов»**).\n"
            f"* Если официальный реестр **TNS** выдаст **`No results found`** (пусто), а в каталоге звёзд **AAVSO VSX** (с галочкой `Decimal °` и радиусом `10 arc seconds`) по этим координатам тоже пусто — объект действительно новый, и можно оформлять заявку на своё имя!"
        )

with tab_ztf:
    st.subheader("🔭 Поиск вспышек телескопа ZTF в зоне прилёта гравитационной волны")
    st.caption("Если столкнулись нейтронные звёзды, в этой точке неба может вспыхнуть килоновая. Проверяем базу телескопа ZTF в радиусе 3 угловых минут:")
    if cand.ztf_hits:
        ztf_rows = []
        for z in cand.ztf_hits:
            oid = z.get("oid", "")
            ra_z = round(float(z.get("meanra", 0)), 5)
            dec_z = round(float(z.get("meandec", 0)), 5)
            ztf_rows.append({
                "Код объекта ZTF": oid,
                "Что это (нейросеть ZTF)": z.get("class", "неизвестно"),
                "Уверенность": f"{round(float(z.get('probability', 0))*100, 1)}%",
                "Снимков": z.get("ndet", 0),
                "Открыть карточку ZTF": "https://alerce." + f"online/object/{oid}",
                "Проверить в TNS": "https://www.wis-tns." + f"org/search?ra={ra_z}&decl={dec_z}&radius=5&coords_unit=arcsec"
            })
        st.dataframe(
            ztf_rows,
            column_config={
                "Открыть карточку ZTF": st.column_config.LinkColumn("Карточка ALeRCE"),
                "Проверить в TNS": st.column_config.LinkColumn("Поиск в TNS")
            },
            use_container_width=True
        )
    else:
        st.info("В радиусе 3 угловых минут от пика волны оптических вспышек ZTF не найдено (для слияния двух чёрных дыр это нормально — они не светятся).")

with tab_new_objects:
    st.subheader("🔥 Поиск новых космических объектов в живом потоке телескопа ZTF")
    st.caption("Программа прямо сейчас сканирует свежие снимки неба телескопа ZTF, отбрасывает известные звёзды и показывает объекты, которых ещё нет в каталогах:")
    new_ztf = scan_new_ztf_discoveries()
    if new_ztf:
        st.dataframe(
            new_ztf,
            column_config={
                "ALeRCE": st.column_config.LinkColumn("Снимки объекта"),
                "TNS": st.column_config.LinkColumn("Проверить в реестре TNS")
            },
            use_container_width=True
        )
    else:
        st.info("Сейчас свежих некаталогизированных объектов в первом пакете нет — нажмите «🔄 Обновить поток из космоса» чуть позже.")

with tab_audio:
    st.subheader("🔊 Подлинная запись гравитационной волны с детектора LIGO")
    st.caption("Нажмите кнопку ниже — программа скачает реальный файл замеров лазерного детектора LIGO из каталога GWOSC, очистит его от шума Земли и покажет график самой волны и плеер.")

    if "нейтронных звёзд" in cand.mass.what_is_it:
        cat = "BNS"
    elif "разорвала" in cand.mass.what_is_it or "нейтронную" in cand.mass.what_is_it:
        cat = "NSBH"
    else:
        cat = "BBH"

    if st.button("🎵 Загрузить и послушать реальный удар (LIGO)", type="primary"):
        with st.spinner("Скачиваю реальную запись колебаний пространства-времени из архива LIGO..."):
            wav_bytes, wave_arr, msg = load_real_ligo_audio(cat)
        if wav_bytes:
            st.success(msg)
            st.audio(wav_bytes, format="audio/wav")
            if wave_arr is not None:
                st.markdown("**📈 График звуковой волны (видно, как разгоняется сигнал перед ударом):**")
                st.line_chart(wave_arr, height=180)
        else:
            st.warning(msg)
