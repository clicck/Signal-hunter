"""
Signal Hunter v1.0 — единый Streamlit-файл.
Ловит GW-алерты GraceDB, читает skymap, находит пик RA/Dec, делает кросс-матч
по SIMBAD, оценивает новизну, считает массу в M☉ и гравитационный радиус,
плюс вкладки для пульсаров/FRB и блуждающих/аккрецирующих ЧД.
"""

from __future__ import annotations

import io
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Any, Optional

import requests
import streamlit as st

try:
    import numpy as np
    from astropy.io import fits
    import healpy as hp
    SKYMAP_OK = True
except Exception:
    SKYMAP_OK = False
    np = None
    fits = None
    hp = None

# ============================================================================
# КОНСТАНТЫ
# ============================================================================

GM_SUN_OVER_C2_KM = 1.476625
SCHWARZSCHILD_KM_PER_MSUN = 2.0 * GM_SUN_OVER_C2_KM  # ≈ 2.95325 км / M☉
AU_KM = 149_597_870.7
RSUN_KM = 695_700.0

GRACEDB_BASE = "https://gracedb.ligo.org"
GRACEDB_SUPEREVENTS = f"{GRACEDB_BASE}/api/superevents/"
SIMBAD_TAP = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"

st.set_page_config(page_title="Signal Hunter", page_icon="🔭", layout="wide")


# ============================================================================
# МОДЕЛИ
# ============================================================================

@dataclass
class MassInfo:
    mass_msun: Optional[float] = None
    chirp_msun: Optional[float] = None
    m1_msun: Optional[float] = None
    m2_msun: Optional[float] = None
    final_msun: Optional[float] = None
    method: str = ""
    note: str = ""
    class_label: str = "неизвестно"

    @property
    def rg_km(self) -> Optional[float]:
        if self.mass_msun is None:
            return None
        return SCHWARZSCHILD_KM_PER_MSUN * self.mass_msun

    @property
    def rg_au(self) -> Optional[float]:
        if self.rg_km is None:
            return None
        return self.rg_km / AU_KM

    @property
    def rg_rsun(self) -> Optional[float]:
        if self.rg_km is None:
            return None
        return self.rg_km / RSUN_KM


@dataclass
class SkymapInfo:
    ra: Optional[float] = None
    dec: Optional[float] = None
    area90_deg2: Optional[float] = None
    area50_deg2: Optional[float] = None
    distance_mpc: Optional[float] = None
    source: str = "нет"


@dataclass
class CrossmatchInfo:
    performed: bool = False
    catalog: str = "SIMBAD"
    radius_arcsec: float = 0.0
    total_hits: int = 0
    interesting_hits: list[dict] = field(default_factory=list)
    pulsar_hits: list[dict] = field(default_factory=list)
    nearest_name: Optional[str] = None
    nearest_sep_arcsec: Optional[float] = None
    note: str = ""


@dataclass
class Candidate:
    channel: str
    source_id: str
    timestamp: float
    parameters: dict[str, Any] = field(default_factory=dict)
    labels: list[str] = field(default_factory=list)
    skymap: SkymapInfo = field(default_factory=SkymapInfo)
    crossmatch: CrossmatchInfo = field(default_factory=CrossmatchInfo)
    mass: MassInfo = field(default_factory=MassInfo)
    novelty_score: int = 0
    reasons: list[str] = field(default_factory=list)
    hypothesis: str = "не классифицируется"
    confidence: str = "низкая"
    alternatives: list[str] = field(default_factory=list)
    checklist: list[str] = field(default_factory=list)
    disqualified: bool = False
    verdict: str = "🟡 Требует проверки"
    is_fallback: bool = False


# ============================================================================
# УТИЛИТЫ
# ============================================================================

def absolute_url(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    if url.startswith("http"):
        return url
    if url.startswith("/"):
        return GRACEDB_BASE + url
    return GRACEDB_BASE + "/" + url


def parse_ts(s: Any) -> float:
    if s is None:
        return 0.0
    if isinstance(s, (int, float)):
        return float(s)
    text = str(s).strip().replace(" UTC", "+00:00").replace("Z", "+00:00")
    if "T" not in text and " " in text:
        text = text.replace(" ", "T", 1)
    try:
        return datetime.fromisoformat(text).timestamp()
    except Exception:
        pass
    try:
        return datetime.strptime(str(s)[:19], "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=timezone.utc
        ).timestamp()
    except Exception:
        return 0.0


def to_float(x: Any) -> Optional[float]:
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, dict):
        for k in ("best", "value", "median", "mean", "lower", "upper"):
            if k in x and isinstance(x[k], (int, float)):
                return float(x[k])
        return None
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(x))
    return float(m.group()) if m else None


def angular_sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    dra = r2 - r1
    ddec = d2 - d1
    a = math.sin(ddec / 2) ** 2 + math.cos(d1) * math.cos(d2) * math.sin(dra / 2) ** 2
    c = 2 * math.asin(min(1.0, math.sqrt(a)))
    return math.degrees(c) * 3600.0


def deep_find(obj: Any, target_keys: tuple[str, ...], max_depth: int = 4) -> Any:
    """Рекурсивный поиск ключа в вложенных словарях GraceDB."""
    if max_depth < 0:
        return None
    if isinstance(obj, dict):
        lower_map = {str(k).lower(): v for k, v in obj.items()}
        for key in target_keys:
            if key.lower() in lower_map:
                val = lower_map[key.lower()]
                if val is not None:
                    return val
        for v in obj.values():
            if isinstance(v, (dict, list)):
                found = deep_find(v, target_keys, max_depth - 1)
                if found is not None:
                    return found
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                found = deep_find(item, target_keys, max_depth - 1)
                if found is not None:
                    return found
    return None


# ============================================================================
# ФИЗИКА: МАССА И РАЗМЕР ЧД В M☉
# ============================================================================

def masses_from_chirp(chirp: float, q: float) -> tuple[float, float]:
    q = max(0.05, min(1.0, q))
    eta = q / (1.0 + q) ** 2
    m_tot = chirp / (eta ** 0.6)
    m1 = m_tot / (1.0 + q)
    m2 = q * m1
    return m1, m2


def classify_compact_object(mass_msun: Optional[float]) -> str:
    if mass_msun is None:
        return "неизвестно (нет массы в алерте)"
    if mass_msun < 2.2:
        return "нейтронная звезда / BNS"
    if mass_msun < 100.0:
        return "чёрная дыра звёздной массы (BBH / BH-NS)"
    if mass_msun < 1.0e5:
        return "чёрная дыра промежуточной массы (IMBH)"
    return "сверхмассивная чёрная дыра (SMBH)"


def extract_mass_info(all_data: dict, labels: list[str]) -> MassInfo:
    m1 = to_float(deep_find(all_data, ("mass_1_source", "mass1_source", "mass_1", "mass1", "m1")))
    m2 = to_float(deep_find(all_data, ("mass_2_source", "mass2_source", "mass_2", "mass2", "m2")))
    chirp = to_float(deep_find(all_data, ("chirp_mass_source", "chirp_mass", "mchirp", "chirp")))
    final_m = to_float(deep_find(all_data, ("final_mass_source", "final_mass")))
    q = to_float(deep_find(all_data, ("q", "mass_ratio")))
    z = to_float(deep_find(all_data, ("redshift", "z"))) or 0.0

    info = MassInfo(chirp_msun=chirp, final_msun=final_m)

    if m1 is not None and m2 is not None:
        m_tot = m1 + m2
        info.m1_msun = m1
        info.m2_msun = m2
        info.mass_msun = m_tot
        info.method = "mass_1_source + mass_2_source (GraceDB)"
        info.note = f"m1 ≈ {m1:.2f} M☉, m2 ≈ {m2:.2f} M☉"
        if chirp is None:
            info.chirp_msun = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
        info.class_label = classify_compact_object(m_tot)
        return info

    if chirp is not None:
        if q is not None and q > 0:
            m1f, m2f = masses_from_chirp(chirp, q)
            m_tot = (m1f + m2f) / (1 + z) if z else (m1f + m2f)
            info.m1_msun = m1f / (1 + z) if z else m1f
            info.m2_msun = m2f / (1 + z) if z else m2f
            info.mass_msun = m_tot
            info.method = f"chirp_mass + q={q:.2f}"
            info.note = f"m1 ≈ {info.m1_msun:.2f} M☉, m2 ≈ {info.m2_msun:.2f} M☉"
        else:
            # для равных масс eta=0.25 -> M_tot = chirp / 0.25^0.6 ≈ 2.297 * chirp
            m_tot_eq = chirp * 2.2974
            info.mass_msun = m_tot_eq
            info.method = "chirp_mass (оценка при равных массах q≈1)"
            info.note = (
                f"chirp mass = {chirp:.2f} M☉; для q=0.5–1 общая масса "
                f"≈ {chirp*2.3:.1f}–{chirp*2.6:.1f} M☉"
            )
        info.class_label = classify_compact_object(info.mass_msun)
        return info

    # Массы нет в первичном алерте — даём ориентир по меткам BBH/BNS/NSBH
    up_labels = [l.upper() for l in labels]
    if any("BBH" in l for l in up_labels):
        info.class_label = "чёрная дыра звёздной массы (BBH по метке)"
        info.note = "масса не передана в первичном алерте; ориентир BBH: 10–80 M☉ (r_g ≈ 30–240 км)"
        info.method = "оценка по классу BBH"
    elif any("BNS" in l for l in up_labels):
        info.class_label = "нейтронная звезда / BNS (по метке)"
        info.note = "масса не передана; ориентир BNS: 1.2–1.6 M☉ каждая (r_g ≈ 3.5–4.7 км)"
        info.method = "оценка по классу BNS"
    elif any("NSBH" in l for l in up_labels):
        info.class_label = "BH–NS (по метке)"
        info.note = "масса не передана; ориентир BH: 5–20 M☉, NS: 1.2–2.0 M☉"
        info.method = "оценка по классу NSBH"
    else:
        info.class_label = "неизвестно (нет массы и метки класса)"
    return info


# ============================================================================
# SKYMAP: ЧТЕНИЕ, ПИК RA/DEC, ПЛОЩАДЬ, РАССТОЯНИЕ
# ============================================================================

def _flatten_multiorder(uniq: np.ndarray, prob: np.ndarray):
    """Разворачивает multiorder UNIQ-пиксели, возвращает (ra_peak, dec_peak, area50, area90)."""
    uniq = np.asarray(uniq, dtype=np.int64)
    prob = np.asarray(prob, dtype=float)

    orders = np.floor((np.log2(np.maximum(uniq, 1)) - 4) / 2).astype(int)
    # Проверка: order = (uniq.bit_length() - 5) // 2
    orders = np.array([(int(u).bit_length() - 5) // 2 for u in uniq], dtype=int)

    best_idx = int(np.argmax(prob))
    u_best = int(uniq[best_idx])
    o_best = max(0, (u_best.bit_length() - 5) // 2)
    base_best = 1 << (2 * o_best + 4)
    pix_best = u_best - base_best
    nside_best = 1 << o_best
    theta, phi = hp.pix2ang(nside_best, pix_best, nest=True)
    ra = float(np.degrees(phi))
    dec = float(90.0 - np.degrees(theta))

    order_idx = np.argsort(prob)[::-1]
    cum = 0.0
    area50 = None
    area90 = None
    total = float(np.sum(prob)) or 1.0
    for idx in order_idx:
        p = float(prob[idx]) / total
        cum += p
        o = max(0, (int(uniq[idx]).bit_length() - 5) // 2)
        nside = 1 << o
        pix_area = hp.nside2pixarea(nside, degrees=True)
        if area50 is None and cum >= 0.50:
            area50 = area50 or 0.0
            # уже накопили; ниже оценим приблизительно по числу пикселей
        if area90 is None and cum >= 0.90:
            area90 = 0.0
            break

    # Точнее считаем площадь по числу пикселей до порога
    cum = 0.0
    npix90 = 0.0
    npix50 = 0.0
    got50 = got90 = False
    for idx in order_idx:
        p = float(prob[idx]) / total
        cum += p
        o = max(0, (int(uniq[idx]).bit_length() - 5) // 2)
        nside = 1 << o
        pix_area = hp.nside2pixarea(nside, degrees=True)
        if not got50:
            npix50 += pix_area
            if cum >= 0.50:
                got50 = True
                area50 = npix50
        if not got90:
            npix90 += pix_area
            if cum >= 0.90:
                got90 = True
                area90 = npix90
                break
    return ra, dec, area50, area90


@st.cache_data(ttl=3600, show_spinner=False)
def read_skymap_from_url(url: str) -> dict:
    """Скачивает FITS и возвращает RA/Dec пика, площади 50/90%, расстояние."""
    if not SKYMAP_OK:
        return {"error": "healpy/astropy не установлены"}
    try:
        r = requests.get(url, timeout=60, allow_redirects=True)
        r.raise_for_status()
        content = r.content
    except Exception as exc:
        return {"error": f"ошибка скачивания skymap: {exc}"}

    try:
        with fits.open(io.BytesIO(content)) as hdul:
            hdu = None
            for h in hdul:
                if h.data is not None and getattr(h.data, "names", None) and "PROB" in h.data.names:
                    hdu = h
                    break
            if hdu is None:
                return {"error": "в FITS нет таблицы с колонкой PROB"}

            data = hdu.data
            hdr = hdu.header
            prob = np.asarray(data["PROB"], dtype=float)

            # Расстояние, если есть
            dist_mpc = None
            names_lower = [n.lower() for n in data.names]
            if "distmean" in names_lower:
                idx_c = names_lower.index("distmean")
                dist_mpc = float(np.median(np.asarray(data[data.names[idx_c]], dtype=float)))
            elif "distmu" in names_lower and "distnorm" in names_lower:
                mu = np.asarray(data[data.names[names_lower.index("distmu")]], dtype=float)
                norm = np.asarray(data[data.names[names_lower.index("distnorm")]], dtype=float)
                # d ~ exp(mu), приближённая медиана по весам prob*norm
                w = prob * norm
                if np.sum(w) > 0:
                    d_vals = np.exp(mu)
                    order = np.argsort(d_vals)
                    cw = np.cumsum(w[order]) / np.sum(w[order])
                    j = int(np.searchsorted(cw, 0.5))
                    dist_mpc = float(d_vals[order[min(j, len(d_vals)-1)]])

            # Multiorder?
            if "UNIQ" in data.names:
                uniq = np.asarray(data["UNIQ"], dtype=np.int64)
                ra, dec, a50, a90 = _flatten_multiorder(uniq, prob)
                return {
                    "ra": ra, "dec": dec,
                    "area50_deg2": a50, "area90_deg2": a90,
                    "distance_mpc": dist_mpc,
                    "source": "skymap multiorder (peak)",
                }

            # Обычный HEALPix
            nside = int(hdr.get("NSIDE", 0))
            ordering = str(hdr.get("ORDERING", "RING")).upper()
            nest = ordering.startswith("NEST")
            if nside <= 0:
                nside = hp.npix2nside(len(prob))

            idx_best = int(np.argmax(prob))
            theta, phi = hp.pix2ang(nside, idx_best, nest=nest)
            ra = float(np.degrees(phi))
            dec = float(90.0 - np.degrees(theta))

            total = float(np.sum(prob)) or 1.0
            order_idx = np.argsort(prob)[::-1]
            pix_area = hp.nside2pixarea(nside, degrees=True)
            cum = 0.0
            n50 = n90 = None
            for k, idx in enumerate(order_idx):
                cum += float(prob[idx]) / total
                if n50 is None and cum >= 0.50:
                    n50 = (k + 1) * pix_area
                if cum >= 0.90:
                    n90 = (k + 1) * pix_area
                    break

            return {
                "ra": ra, "dec": dec,
                "area50_deg2": n50, "area90_deg2": n90,
                "distance_mpc": dist_mpc,
                "source": f"skymap peak (nside={nside}, {ordering})",
            }
    except Exception as exc:
        return {"error": f"ошибка парсинга skymap: {exc}"}


# ============================================================================
# GRACEDB: POLL + ФАЙЛЫ + ДЕТАЛИ
# ============================================================================

@st.cache_data(ttl=60, show_spinner=False)
def gracedb_poll(since_iso: str, limit: int = 20, allow_fallback: bool = True) -> list[dict]:
    try:
        r = requests.get(GRACEDB_SUPEREVENTS, params={"format": "json", "count": 200}, timeout=30)
        r.raise_for_status()
        events = r.json().get("superevents", [])
    except Exception as exc:
        st.error(f"GraceDB ошибка: {exc}")
        return []

    for ev in events:
        ev["_ts"] = parse_ts(ev.get("created"))
        ev["_fallback"] = False

    events_sorted = sorted(events, key=lambda e: e["_ts"], reverse=True)
    since_ts = parse_ts(since_iso)
    in_window = [e for e in events_sorted if e["_ts"] >= since_ts]
    if in_window:
        return in_window[:limit]

    if allow_fallback and events_sorted:
        fallback = events_sorted[:limit]
        for e in fallback:
            e["_fallback"] = True
        return fallback
    return []


@st.cache_data(ttl=300, show_spinner=False)
def fetch_json(url: Optional[str]) -> dict:
    url = absolute_url(url)
    if not url:
        return {}
    try:
        r = requests.get(url, params={"format": "json"}, timeout=20, allow_redirects=True)
        if r.ok:
            return r.json()
        # иногда format=json не нужен / ломает endpoint
        r2 = requests.get(url, timeout=20, allow_redirects=True)
        if r2.ok:
            return r2.json()
    except Exception:
        pass
    return {}


@st.cache_data(ttl=300, show_spinner=False)
def list_event_files(event_url: Optional[str], superevent_url: Optional[str]) -> list[dict]:
    """Возвращает список файлов из /files/ события и/или superevent."""
    all_files: list[dict] = []
    for base in (event_url, superevent_url):
        if not base:
            continue
        base = absolute_url(base).rstrip("/")
        files_url = base + "/files/"
        try:
            r = requests.get(files_url, timeout=20, allow_redirects=True)
            if not r.ok:
                r = requests.get(files_url, params={"format": "json"}, timeout=20, allow_redirects=True)
            if r.ok:
                data = r.json()
                items = data.get("files") if isinstance(data, dict) else data
                if isinstance(items, dict):
                    items = list(items.values())
                if isinstance(items, list):
                    for it in items:
                        if isinstance(it, dict):
                            name = it.get("name") or it.get("fileName") or ""
                            link = it.get("link") or it.get("url") or ""
                            if name:
                                all_files.append({
                                    "name": name,
                                    "url": absolute_url(link) if link else f"{files_url}{name}",
                                })
        except Exception:
            continue
    # убрать дубли по имени
    seen = set()
    uniq = []
    for f in all_files:
        if f["name"] not in seen:
            seen.add(f["name"])
            uniq.append(f)
    return uniq


def choose_skymap_url(files: list[dict], details: dict, ev_summary: dict) -> Optional[str]:
    # 1) сначала ссылки skymap_fits из details
    for obj in (details, ev_summary):
        links = obj.get("links") or {}
        for k in ("skymap_fits", "skymap"):
            if links.get(k):
                return absolute_url(links[k])

    # 2) выбираем из списка файлов: сначала плоские .fits.gz, потом multiorder
    names = [(f["name"].lower(), f["url"]) for f in files]
    for pref in ("bayestar.fits.gz", "cwb.fits.gz", "lib.fits.gz", "skymap.fits.gz", "bayestar.fits"):
        for n, u in names:
            if n.endswith(pref):
                return u
    for n, u in names:
        if n.endswith((".fits.gz", ".fits")) and "multiorder" not in n and "em_" not in n:
            return u
    for n, u in names:
        if n.endswith((".fits.gz", ".fits")):
            return u
    return None


# ============================================================================
# SIMBAD CROSSMATCH
# ============================================================================

@st.cache_data(ttl=3600, show_spinner=False)
def simbad_cone(ra: float, dec: float, radius_arcsec: float) -> list[dict]:
    radius_deg = radius_arcsec / 3600.0
    query = (
        "SELECT TOP 80 main_id, ra, dec, otype FROM basic "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra}, {dec}, {radius_deg})) = 1"
    )
    try:
        r = requests.get(
            SIMBAD_TAP,
            params={"REQUEST": "doQuery", "LANG": "ADQL",
                    "FORMAT": "json", "QUERY": query},
            timeout=30,
        )
        r.raise_for_status()
        data = r.json()
        cols = [c["name"] for c in data.get("metadata", [])]
        return [dict(zip(cols, row)) for row in data.get("data", [])]
    except Exception:
        return []


STAR_OTYPES = {"*", "V*", "**", "Star", "PM*", "Er*", "WD*", "RG*", "HB*", "sg*"}
EXOTIC_OTYPES = {"Psr", "Pulsar", "FRB", "BH", "AGN", "QSO", "BLL", "Sy1", "Sy2", "TDE", "SN", "Nova"}


def crossmatch_simbad(ra: Optional[float], dec: Optional[float], radius_arcsec: float) -> CrossmatchInfo:
    if ra is None or dec is None:
        return CrossmatchInfo(performed=False, note="нет координат (skymap не прочитан)")
    hits = simbad_cone(ra, dec, radius_arcsec)
    info = CrossmatchInfo(
        performed=True,
        radius_arcsec=radius_arcsec,
        total_hits=len(hits),
    )
    best_sep = 1e18
    for h in hits:
        otype = str(h.get("otype") or "").strip()
        h_ra = to_float(h.get("ra"))
        h_dec = to_float(h.get("dec"))
        sep = None
        if h_ra is not None and h_dec is not None:
            sep = angular_sep_arcsec(ra, dec, h_ra, h_dec)
            if sep < best_sep:
                best_sep = sep
                info.nearest_name = h.get("main_id")
                info.nearest_sep_arcsec = sep
        rec = {"main_id": h.get("main_id"), "otype": otype, "sep_arcsec": sep}
        if otype not in STAR_OTYPES:
            info.interesting_hits.append(rec)
        if otype in ("Psr", "Pulsar") or "Psr" in otype:
            info.pulsar_hits.append(rec)

    info.interesting_hits.sort(key=lambda x: x.get("sep_arcsec") or 1e18)
    info.note = (
        f"SIMBAD: {info.total_hits} объектов в {radius_arcsec:.0f}\", "
        f"не-звёзд: {len(info.interesting_hits)}, пульсаров: {len(info.pulsar_hits)}"
    )
    return info


# ============================================================================
# КЛАССИФИКАЦИЯ + СКОРИНГ + ВЕРДИКТ
# ============================================================================

CHECKLIST_GW = [
    "Проверить FAR, joint_far и p_astro в GraceDB",
    "Посмотреть skymap: площадь 90% и расстояние",
    "Проверить объекты SIMBAD вокруг пика skymap (не пульсар/AGN/TDE?)",
    "Сверить с GWTC / GCN — не опубликовано ли ранее",
    "Проверить, не Terrestrial/Retraction ли метка",
]

CHECKLIST_PULSAR = [
    "Пересчитать DM по поддиапазонам",
    "Проверить RFI и известные передатчики",
    "Проверить ATNF / SIMBAD на известный пульсар в луче",
    "Проверить повторяемость (FRBCAT)",
    "Проверить поляризацию и ширину импульса",
]

CHECKLIST_WANDERING = [
    "Измерить offset от фотометрического центра галактики (arcsec → кпк)",
    "Проверить компактность радиоисточника (VLBI)",
    "Исключить фоновый AGN по красному смещению / спектру",
    "Проверить наличие X-ray (Chandra) и оптического контрагента",
    "Оценить массу по M–σ или вириальному методу",
]


def build_gw_candidate(ev_summary: dict, details: dict, files: list[dict]) -> Candidate:
    sid = ev_summary.get("superevent_id") or "unknown"
    ts = ev_summary.get("_ts") or parse_ts(ev_summary.get("created"))
    labels = [str(x) for x in (ev_summary.get("labels") or [])]

    all_data = {"summary": ev_summary, "details": details}
    far = to_float(ev_summary.get("far")) or to_float(deep_find(details, ("far",)))
    joint_far = to_float(ev_summary.get("joint_far")) or to_float(deep_find(details, ("joint_far",)))
    p_astro = to_float(ev_summary.get("p_astro")) or to_float(deep_find(details, ("p_astro",)))

    # skymap
    skymap_url = choose_skymap_url(files, details, ev_summary)
    sky = SkymapInfo()
    if skymap_url:
        res = read_skymap_from_url(skymap_url)
        if "error" not in res:
            sky = SkymapInfo(
                ra=res.get("ra"),
                dec=res.get("dec"),
                area50_deg2=res.get("area50_deg2"),
                area90_deg2=res.get("area90_deg2"),
                distance_mpc=res.get("distance_mpc"),
                source=res.get("source", "skymap"),
            )
        else:
            sky.source = res["error"]
    else:
        # пробуем ra/dec из extra/details
        ra = to_float(deep_find(all_data, ("ra", "ra_deg", "right_ascension")))
        dec = to_float(deep_find(all_data, ("dec", "dec_deg", "declination")))
        if ra is not None and dec is not None:
            sky = SkymapInfo(ra=ra, dec=dec, source="event/extra поля")
        else:
            sky.source = "skymap не найден и ra/dec отсутствуют"

    # кросс-матч
    if sky.ra is not None and sky.dec is not None:
        radius = 3600.0 if sky.source.startswith("skymap") else 120.0
        xm = crossmatch_simbad(sky.ra, sky.dec, radius)
    else:
        xm = CrossmatchInfo(performed=False, note=sky.source)

    # масса
    mass = extract_mass_info(all_data, labels)

    # параметры
    params = {
        "far": far,
        "joint_far": joint_far,
        "p_astro": p_astro,
        "preferred_event": ev_summary.get("preferred_event"),
        "area90_deg2": sky.area90_deg2,
        "distance_mpc": sky.distance_mpc,
    }

    cand = Candidate(
        channel="gracedb_gw",
        source_id=sid,
        timestamp=ts,
        parameters=params,
        labels=labels,
        skymap=sky,
        crossmatch=xm,
        mass=mass,
        is_fallback=bool(ev_summary.get("_fallback")),
        checklist=CHECKLIST_GW,
    )

    up_labels = [l.upper() for l in labels]

    # дисквалификация
    if any("TERRESTRIAL" in l or "RETRACTION" in l or "TEST" in l for l in up_labels):
        cand.disqualified = True
        cand.reasons.append("метка Terrestrial / Retraction / Test — не новый астрофизический сигнал")

    # скоринг
    if not cand.disqualified:
        if far is not None and far < 1e-7:
            cand.novelty_score += 1
            cand.reasons.append(f"низкий FAR={far:.2e} (+1)")
        if joint_far is not None and joint_far < 1e-8:
            cand.novelty_score += 1
            cand.reasons.append(f"очень низкий joint_far={joint_far:.2e} (+1)")
        if p_astro is not None and p_astro > 0.9:
            cand.novelty_score += 1
            cand.reasons.append(f"высокий p_astro={p_astro:.2f} (+1)")
        if cand.is_fallback:
            cand.reasons.append("событие вне выбранного окна (показан архивный/последний superevent)")
        else:
            cand.novelty_score += 1
            cand.reasons.append("свежий алерт в выбранном временном окне (+1)")

        if sky.area90_deg2 is not None and sky.area90_deg2 < 200:
            cand.novelty_score += 1
            cand.reasons.append(f"хорошая локализация: 90% площадь {sky.area90_deg2:.1f} deg² (+1)")

        if xm.performed:
            if not xm.pulsar_hits and len(xm.interesting_hits) == 0:
                cand.novelty_score += 2
                cand.reasons.append("в SIMBAD вокруг пика skymap нет не-звёздных/пульсарных объектов (+2)")
            else:
                cand.reasons.append(
                    f"в SIMBAD есть интересные объекты: {len(xm.interesting_hits)} "
                    f"(пульсаров: {len(xm.pulsar_hits)}) — проверить вручную"
                )
        else:
            cand.reasons.append(f"кросс-матч не выполнен: {xm.note}")

    # гипотеза
    why = []
    if far is not None and far < 1e-8:
        why.append(f"FAR={far:.1e}")
    if joint_far is not None and joint_far < 1e-9:
        why.append(f"joint_far={joint_far:.1e}")
    if p_astro is not None and p_astro > 0.9:
        why.append(f"p_astro={p_astro:.2f}")
    for lab in ("BBH", "BNS", "NSBH", "IMBH", "CBC", "BURST"):
        if any(lab in l for l in up_labels):
            why.append(f"метка {lab}")

    if cand.disqualified:
        cand.hypothesis = "фоновое / отозванное событие"
        cand.confidence = "высокая"
        cand.verdict = "🔴 Известный/фоновый/отозванный"
    else:
        cand.hypothesis = f"GW-кандидат: {mass.class_label}"
        cand.confidence = "средняя" if why else "низкая"
        cand.alternatives = ["шум/инструментальный артефакт", "известное событие GWTC"]
        if cand.novelty_score >= 4:
            cand.verdict = "🟢 Скорее всего НОВЫЙ кандидат"
        else:
            cand.verdict = "🟡 Требует проверки"
        if why:
            cand.reasons.extend([f"признак: {w}" for w in why])

    return cand


def demo_gw_candidate() -> Candidate:
    # демо-событие с реальным SIMBAD-кросс-матчем
    demo_ra, demo_dec = 123.45, -21.3
    xm = crossmatch_simbad(demo_ra, demo_dec, 1800.0)
    sky = SkymapInfo(ra=demo_ra, dec=demo_dec, area90_deg2=120.0, distance_mpc=410.0,
                     source="демо skymap peak")
    all_data = {
        "chirp_mass_source": 30.2,
        "mass_1_source": 36.0,
        "mass_2_source": 29.0,
        "redshift": 0.09,
    }
    mass = extract_mass_info(all_data, ["BBH"])
    cand = Candidate(
        channel="gracedb_gw",
        source_id="S DEMO",
        timestamp=datetime.now(timezone.utc).timestamp(),
        parameters={"far": 1e-9, "joint_far": 1e-10, "p_astro": 0.96},
        labels=["BBH", "CBC"],
        skymap=sky,
        crossmatch=xm,
        mass=mass,
        checklist=CHECKLIST_GW,
    )
    cand.novelty_score = 5
    cand.reasons = [
        "демо: низкий FAR=1e-9 (+1)",
        "демо: p_astro=0.96 (+1)",
        "демо: хорошая локализация 120 deg² (+1)",
        "демо: проверен SIMBAD вокруг пика",
    ]
    cand.hypothesis = f"GW-кандидат: {mass.class_label}"
    cand.confidence = "средняя"
    cand.alternatives = ["шум/инструментальный артефакт", "известное событие GWTC"]
    cand.verdict = "🟢 Скорее всего НОВЫЙ кандидат (демо)"
    return cand


# ============================================================================
# ВКЛАДКА 2: ПУЛЬСАРЫ / FRB / РАДИО
# ============================================================================

def make_radio_candidate(
    ra: Optional[float],
    dec: Optional[float],
    dm: Optional[float],
    period: Optional[float],
    snr: Optional[float],
    source_id: str,
    radius_arcsec: float,
) -> Candidate:
    xm = crossmatch_simbad(ra, dec, radius_arcsec) if (ra is not None and dec is not None) else CrossmatchInfo(performed=False, note="нет координат")
    cand = Candidate(
        channel="radio_pulsar_frb",
        source_id=source_id,
        timestamp=datetime.now(timezone.utc).timestamp(),
        parameters={"dm": dm, "period_s": period, "snr": snr},
        crossmatch=xm,
        checklist=CHECKLIST_PULSAR,
    )
    if snr is not None and snr >= 8:
        cand.novelty_score += 1
        cand.reasons.append(f"SNR={snr:.1f} >= 8 (+1)")
    if xm.performed:
        if xm.pulsar_hits:
            cand.reasons.append(f"найден известный пульсар в SIMBAD: {xm.pulsar_hits[0]['main_id']}")
            cand.hypothesis = "известный пульсар (не новый)"
            cand.verdict = "🔴 Известный объект"
            cand.confidence = "высокая"
        elif len(xm.interesting_hits) == 0:
            cand.novelty_score += 2
            cand.reasons.append("нет известных пульсаров/не-звёздных объектов в SIMBAD (+2)")
            cand.hypothesis = "кандидат в новый пульсар / FRB"
            cand.verdict = "🟢 Скорее всего НОВЫЙ кандидат"
            cand.confidence = "средняя"
        else:
            cand.reasons.append(f"в SIMBAD {len(xm.interesting_hits)} не-звёздных объектов — проверить")
            cand.hypothesis = "кандидат в пульсар / FRB (нужна проверка)"
            cand.verdict = "🟡 Требует проверки"
    else:
        cand.reasons.append(f"кросс-матч не выполнен: {xm.note}")
        cand.hypothesis = "радиосигнал (нет координат для кросс-матча)"
        cand.verdict = "🟡 Требует проверки"

    if dm is not None and dm > 100 and period is None:
        cand.reasons.append(f"высокий DM={dm:.1f} без периода → похоже на FRB")
        cand.alternatives = ["пульсар с одиночным импульсом", "RFI"]
    elif period is not None:
        cand.reasons.append(f"обнаружен период P={period:.4f} s → похоже на пульсар")
        cand.alternatives = ["двойная система / аккрецирующий объект"]
    else:
        cand.alternatives = ["RFI", "известный пульсар"]

    if dm is not None and dm < 3 and period is None:
        cand.disqualified = True
        cand.reasons.append("очень низкий DM < 3 — типично для локального RFI")

    return cand


def parse_voevent_xml(xml_bytes: bytes, radius_arcsec: float) -> Candidate:
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml_bytes)

    def find_text(*tags):
        for tag in tags:
            el = root.find(f".//{{*}}{tag}")
            if el is not None and el.text:
                return el.text.strip()
        return None

    ra = to_float(find_text("RA", "ra", "RightAscension"))
    dec = to_float(find_text("Dec", "dec", "Declination"))
    dm = to_float(find_text("DM", "dm"))
    period = to_float(find_text("Period", "period"))
    snr = to_float(find_text("SNR", "snr", "Significance"))
    ivorn = root.attrib.get("ivorn") or find_text("EventIVORN") or "VOEvent"
    ev_type = root.attrib.get("type") or "Detection"

    cand = make_radio_candidate(ra, dec, dm, period, snr, ivorn, radius_arcsec)
    cand.parameters["event_type"] = ev_type
    if ev_type == "Retraction":
        cand.disqualified = True
        cand.verdict = "🔴 Отозванный алерт"
        cand.reasons.append("VOEvent type=Retraction")
    return cand


# ============================================================================
# ВКЛАДКА 3: БЛУЖДАЮЩИЕ / АККРЕЦИРУЮЩИЕ ЧД
# ============================================================================

def make_bh_candidate(
    ra: float,
    dec: float,
    offset_arcsec: float,
    redshift: float,
    sigma_kms: Optional[float],
    mass_input_msun: Optional[float],
    xray_flag: bool,
    radio_flag: bool,
    radius_arcsec: float,
) -> Candidate:
    xm = crossmatch_simbad(ra, dec, radius_arcsec)
    cand = Candidate(
        channel="bh_wandering_accreting",
        source_id=f"BH-{ra:.3f}{dec:+.3f}",
        timestamp=datetime.now(timezone.utc).timestamp(),
        parameters={
            "offset_arcsec": offset_arcsec,
            "redshift": redshift,
            "sigma_kms": sigma_kms,
            "xray": xray_flag,
            "radio": radio_flag,
        },
        crossmatch=xm,
        checklist=CHECKLIST_WANDERING,
    )

    mass_val = mass_input_msun
    method = "ручной ввод массы"
    note = ""

    if mass_val is None and sigma_kms is not None and sigma_kms > 0:
        # M-sigma: log10(M/M☉) ≈ 8.32 + 5.64 * log10(sigma / 200 km/s)
        log_m = 8.32 + 5.64 * math.log10(sigma_kms / 200.0)
        mass_val = 10 ** log_m
        method = f"M–σ (σ={sigma_kms:.1f} км/с, ±0.4 dex)"
        note = "косвенная оценка по дисперсии скоростей"

    if mass_val is not None:
        cand.mass = MassInfo(
            mass_msun=mass_val,
            method=method,
            note=note,
            class_label=classify_compact_object(mass_val),
        )
        if offset_arcsec > 2.0:
            cand.reasons.append(f"offset={offset_arcsec:.2f}\" от центра — кандидат в блуждающую/смещённую ЧД")
            cand.hypothesis = "кандидат в блуждающую/смещённую ЧД"
            cand.verdict = "🟢 Скорее всего НОВЫЙ кандидат"
        else:
            cand.hypothesis = "аккрецирующая ЧД в ядре (AGN / XRB)"
            cand.verdict = "🟡 Требует проверки"
    else:
        cand.hypothesis = "ЧД / компактный объект (масса не оценена)"
        cand.verdict = "🟡 Требует проверки"

    if xray_flag:
        cand.reasons.append("есть X-ray признак аккреции (+1)")
        cand.novelty_score += 1
    if radio_flag:
        cand.reasons.append("есть радио-признак (+1)")
        cand.novelty_score += 1
    if offset_arcsec > 2.0:
        cand.novelty_score += 1

    if xm.performed:
        if xm.pulsar_hits:
            cand.reasons.append(f"в SIMBAD известный пульсар: {xm.pulsar_hits[0]['main_id']}")
        if len(xm.interesting_hits) == 0:
            cand.novelty_score += 2
            cand.reasons.append("в SIMBAD нет известных не-звёздных объектов в радиусе (+2)")
        else:
            cand.reasons.append(
                f"в SIMBAD {len(xm.interesting_hits)} объектов (возможен фоновый AGN — проверить redshift)"
            )

    cand.alternatives = ["фоновый AGN", "известный XRB/TDE", "переменная звезда"]
    return cand


# ============================================================================
# UI: РЕНДЕР КАРТОЧКИ
# ============================================================================

def render_card(cand: Candidate) -> None:
    if cand.disqualified:
        icon = "🔴"
    elif cand.novelty_score >= 4:
        icon = "🟢"
    else:
        icon = "🟡"

    fb = "  [архив вне окна]" if cand.is_fallback else ""
    title = f"{icon} {cand.source_id} · score={cand.novelty_score} · {cand.verdict}{fb}"

    with st.expander(title, expanded=cand.novelty_score >= 3):
        c1, c2, c3 = st.columns(3)

        with c1:
            ts_str = (
                datetime.fromtimestamp(cand.timestamp, tz=timezone.utc)
                .strftime("%Y-%m-%d %H:%M:%S UTC")
                if cand.timestamp else "—"
            )
            st.markdown(f"**Время:** {ts_str}")
            st.markdown(f"**Гипотеза:** {cand.hypothesis}")
            st.markdown(f"**Уверенность:** {cand.confidence}")
            if cand.labels:
                st.markdown(f"**Метки:** `{', '.join(cand.labels)}`")
            st.markdown(f"**Вердикт:** {cand.verdict}")

        with c2:
            sk = cand.skymap
            if sk.ra is not None:
                st.markdown(f"**RA / Dec:** {sk.ra:.4f} / {sk.dec:.4f}")
                st.caption(f"координаты: {sk.source}")
            else:
                st.warning(f"Координаты: {sk.source}")
            if sk.area90_deg2 is not None:
                st.markdown(f"**90% площадь:** {sk.area90_deg2:,.1f} deg²")
            if sk.area50_deg2 is not None:
                st.markdown(f"**50% площадь:** {sk.area50_deg2:,.1f} deg²")
            if sk.distance_mpc is not None:
                st.markdown(f"**Расстояние:** {sk.distance_mpc:,.0f} Мпк")

        with c3:
            m = cand.mass
            if m.mass_msun is not None:
                st.markdown(f"**Масса:** {m.mass_msun:.2f} M☉")
                if m.m1_msun and m.m2_msun:
                    st.caption(f"m1 ≈ {m.m1_msun:.2f} M☉, m2 ≈ {m.m2_msun:.2f} M☉")
                if m.chirp_msun:
                    st.caption(f"chirp mass ≈ {m.chirp_msun:.2f} M☉")
                if m.rg_km is not None:
                    st.markdown(
                        f"**Гравитационный радиус:** {m.rg_km:,.1f} км "
                        f"({m.rg_au:.5f} а.е., {m.rg_rsun:.4f} R☉)"
                    )
                if m.method:
                    st.caption(f"метод: {m.method}")
                if m.note:
                    st.caption(m.note)
            else:
                st.markdown(f"**Класс:** {m.class_label}")
                if m.note:
                    st.caption(m.note)

        st.markdown("**Причины скоринга:**")
        for r in cand.reasons:
            st.markdown(f"- {r}")

        if cand.alternatives:
            st.markdown(f"**Альтернативы:** {'; '.join(cand.alternatives)}")

        st.markdown("**Кросс-матч (SIMBAD):**")
        xm = cand.crossmatch
        if xm.performed:
            st.success(f"✅ Выполнен: {xm.note}")
            if xm.nearest_name:
                st.caption(f"Ближайший объект: {xm.nearest_name} ({xm.nearest_sep_arcsec:.1f}\")")
            if xm.pulsar_hits:
                st.warning(f"Пульсары в поле: {[h['main_id'] for h in xm.pulsar_hits[:5]]}")
            if xm.interesting_hits:
                with st.expander(f"Не-звёздные объекты ({len(xm.interesting_hits)})"):
                    for h in xm.interesting_hits[:15]:
                        st.markdown(f"- `{h['main_id']}` · otype=`{h['otype']}` · sep={h['sep_arcsec']}")
        else:
            st.error(f"❌ Не выполнен: {xm.note}")

        st.markdown("**Чек-лист:**")
        key_base = f"chk_{cand.source_id}_{abs(hash(cand.hypothesis))}"
        for i, item in enumerate(cand.checklist):
            st.checkbox(item, key=f"{key_base}_{i}")

        mass_line = f"Mass: {cand.mass.mass_msun:.2f} M☉\n" if cand.mass.mass_msun else f"Mass class: {cand.mass.class_label}\n"
        rg_line = f"r_g: {cand.mass.rg_km:,.1f} km\n" if cand.mass.rg_km else ""
        cross_line = f"Crossmatch: {xm.note}\n"
        draft = (
            f"Subject: Candidate {cand.source_id}\n\n"
            f"Channel: {cand.channel}\n"
            f"Verdict: {cand.verdict}\n"
            f"Hypothesis: {cand.hypothesis}\n"
            f"{mass_line}{rg_line}{cross_line}"
            f"Checklist: {len(cand.checklist)} items\n"
            f"(Черновик — проверить вручную перед отправкой)"
        )
        with st.form(f"alert_{cand.source_id}_{abs(hash(title))}"):
            st.text_area("Черновик заявки (GCN / ATel):", value=draft, height=150)
            st.form_submit_button("📋 Скопировать (человек отправляет)")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    st.title("🔭 Signal Hunter v1.0")
    st.caption(
        "GraceDB GW + skymap + SIMBAD + масса в M☉ и r_g · Пульсары/FRB · Блуждающие/аккрецирующие ЧД"
    )

    if not SKYMAP_OK:
        st.error("healpy / astropy не установлены — skymap не будет читаться. Обнови requirements.txt.")

    if "history" not in st.session_state:
        st.session_state.history = []

    with st.sidebar:
        st.header("⚙️ Настройки")
        hours = st.slider("Окно, часов", 1, 720, 72)
        limit = st.slider("Макс. событий GraceDB", 5, 100, 10)
        min_score = st.slider("Мин. novelty score", 0, 8, 0)
        allow_fallback = st.checkbox("Если пусто — последние в GraceDB", value=True)
        show_dq = st.checkbox("Показать дисквалифицированные", value=False)
        demo_mode = st.checkbox("Демо-кандидат GW (с реальным SIMBAD)", value=False)

        if st.button("🔄 Обновить GraceDB", type="primary"):
            st.cache_data.clear()

        st.divider()
        st.caption("⚠️ Выдаёт кандидатов, не подтверждённые открытия.")

    tab_gw, tab_radio, tab_bh, tab_sum = st.tabs([
        "🌌 GW / Чёрные дыры (GraceDB)",
        "📡 Пульсары / FRB / Радио",
        "🌀 Блуждающие / Аккрецирующие ЧД",
        "📊 Сводка",
    ])

    # ---------------- TAB 1: GW ----------------
    with tab_gw:
        since = (datetime.now(timezone.utc) - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%S")
        gw_cands: list[Candidate] = []

        if demo_mode:
            gw_cands.append(demo_gw_candidate())

        with st.spinner("Опрашиваю GraceDB, качаю skymap, ищу пик и делаю кросс-матч..."):
            events = gracedb_poll(since, limit=limit, allow_fallback=allow_fallback)

        if not events and not demo_mode:
            st.warning("GraceDB не вернул событий. Включи демо-кандидата или нажми «Обновить».")
        elif events:
            fb_count = sum(1 for e in events if e.get("_fallback"))
            if fb_count == len(events):
                st.warning(f"За последние {hours} ч событий нет — показаны последние доступные в GraceDB.")
            else:
                st.success(f"Найдено {len(events)} superevents за {hours} ч")

        for ev in events:
            try:
                links = ev.get("links") or {}
                ev_url = links.get("preferred_event") or links.get("event") or ev.get("preferred_event")
                se_url = links.get("self") or f"/api/superevents/{ev.get('superevent_id')}/"
                details = fetch_json(ev_url)
                files = list_event_files(ev_url, se_url)
                cand = build_gw_candidate(ev, details, files)
                gw_cands.append(cand)
            except Exception as exc:
                st.error(f"Ошибка обработки {ev.get('superevent_id')}: {exc}")

        filtered_gw = [
            c for c in gw_cands
            if c.novelty_score >= min_score and (show_dq or not c.disqualified)
        ]
        filtered_gw.sort(key=lambda c: (c.novelty_score, c.timestamp), reverse=True)

        if not filtered_gw:
            st.info("Нет GW-кандидатов, прошедших фильтр.")
        else:
            for c in filtered_gw:
                render_card(c)
            st.session_state.history.extend(filtered_gw)

    # ---------------- TAB 2: RADIO / PULSARS ----------------
    with tab_radio:
        st.subheader("Пульсары / FRB / радиоимпульсы")
        st.caption("Загрузи VOEvent XML или введи координаты/DM/период вручную — приложение проверит SIMBAD.")

        up = st.file_uploader("VOEvent XML файл", type=["xml", "voevent", "txt"])
        col1, col2, col3 = st.columns(3)
        with col1:
            r_ra = st.number_input("RA (deg)", value=0.0, format="%.5f")
            r_dec = st.number_input("Dec (deg)", value=0.0, format="%.5f")
        with col2:
            r_dm = st.number_input("DM (pc/cm³)", value=0.0, format="%.2f")
            r_period = st.number_input("Период (s), 0 = нет", value=0.0, format="%.5f")
        with col3:
            r_snr = st.number_input("SNR", value=10.0, format="%.1f")
            r_rad = st.number_input("Радиус поиска SIMBAD (arcsec)", value=60.0, format="%.0f")

        if st.button("🔎 Проверить радиосигнал"):
            if up is not None:
                try:
                    cand = parse_voevent_xml(up.read(), r_rad)
                    render_card(cand)
                except Exception as exc:
                    st.error(f"Ошибка парсинга VOEvent: {exc}")
            else:
                cand = make_radio_candidate(
                    ra=r_ra, dec=r_dec, dm=r_dm or None,
                    period=r_period if r_period > 0 else None,
                    snr=r_snr, source_id=f"RAD-{r_ra:.2f}{r_dec:+.2f}",
                    radius_arcsec=r_rad,
                )
                render_card(cand)

    # ---------------- TAB 3: WANDERING / ACCRETING BH ----------------
    with tab_bh:
        st.subheader("Блуждающие / аккрецирующие чёрные дыры")
        col1, col2, col3 = st.columns(3)
        with col1:
            b_ra = st.number_input("RA (deg) ##BH", value=0.0, format="%.5f")
            b_dec = st.number_input("Dec (deg) ##BH", value=0.0, format="%.5f")
            b_offset = st.number_input("Offset от ядра галактики (arcsec)", value=0.0, format="%.2f")
        with col2:
            b_z = st.number_input("Redshift z", value=0.0, format="%.4f")
            b_sigma = st.number_input("σ (км/с), 0 = нет", value=0.0, format="%.1f")
            b_mass = st.number_input("Масса M☉ (0 = оценить по σ)", value=0.0, format="%.1f")
        with col3:
            b_xray = st.checkbox("Есть X-ray признак", value=True)
            b_radio = st.checkbox("Есть радио-признак", value=True)
            b_rad = st.number_input("Радиус SIMBAD (arcsec) ##BH", value=30.0, format="%.0f")

        if st.button("🌀 Проверить объект ЧД"):
            cand = make_bh_candidate(
                ra=b_ra, dec=b_dec, offset_arcsec=b_offset, redshift=b_z,
                sigma_kms=b_sigma if b_sigma > 0 else None,
                mass_input_msun=b_mass if b_mass > 0 else None,
                xray_flag=b_xray, radio_flag=b_radio, radius_arcsec=b_rad,
            )
            render_card(cand)

    # ---------------- TAB 4: SUMMARY ----------------
    with tab_sum:
        st.subheader("Сводка")
        hist: list[Candidate] = st.session_state.history
        if not hist:
            st.info("Пока нет обработанных кандидатов в этой сессии.")
        else:
            rows = []
            for c in hist:
                rows.append({
                    "id": c.source_id,
                    "канал": c.channel,
                    "score": c.novelty_score,
                    "вердикт": c.verdict,
                    "гипотеза": c.hypothesis,
                    "RA": f"{c.skymap.ra:.3f}" if c.skymap.ra is not None else "—",
                    "Dec": f"{c.skymap.dec:.3f}" if c.skymap.dec is not None else "—",
                    "масса M☉": f"{c.mass.mass_msun:.1f}" if c.mass.mass_msun else "—",
                    "r_g, км": f"{c.mass.rg_km:,.0f}" if c.mass.rg_km else "—",
                    "кросс-матч": "✅" if c.crossmatch.performed else "❌",
                    "DQ": "⛔" if c.disqualified else "✅",
                })
            st.dataframe(rows, use_container_width=True)
            st.download_button(
                "⬇️ Скачать JSON",
                data=json.dumps(
                    [{
                        "id": c.source_id, "channel": c.channel,
                        "score": c.novelty_score, "verdict": c.verdict,
                        "hypothesis": c.hypothesis,
                        "ra": c.skymap.ra, "dec": c.skymap.dec,
                        "mass_msun": c.mass.mass_msun,
                        "rg_km": c.mass.rg_km,
                        "reasons": c.reasons,
                    } for c in hist],
                    ensure_ascii=False, indent=2
                ),
                file_name="signal_hunter_candidates.json",
                mime="application/json",
            )


if __name__ == "__main__":
    main()
