"""
Signal Hunter v1.2 — единый Streamlit-файл.
GraceDB + multiorder/standard skymap + SIMBAD + масса в M☉ и r_g + демо новых объектов.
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
SCHWARZSCHILD_KM_PER_MSUN = 2.0 * GM_SUN_OVER_C2_KM  # 2.95325 км / M☉
AU_KM = 149_597_870.7
RSUN_KM = 695_700.0

GRACEDB_BASE = "https://gracedb.ligo.org"
GRACEDB_SUPEREVENTS = f"{GRACEDB_BASE}/api/superevents/"
SIMBAD_TAP = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"

HTTP_HEADERS = {
    "User-Agent": "SignalHunter/1.2 (astrophysics research tool)",
    "Accept": "application/json",
}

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
    physical_radius_km: Optional[float] = None  # для НЗ ~10-13 км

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
    skymap_url: Optional[str] = None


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
    is_demo: bool = False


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


def deep_find(obj: Any, target_keys: tuple[str, ...], max_depth: int = 6) -> Any:
    if max_depth < 0:
        return None
    if isinstance(obj, dict):
        lower_map = {str(k).lower(): v for k, v in obj.items()}
        for key in target_keys:
            if key.lower() in lower_map and lower_map[key.lower()] is not None:
                return lower_map[key.lower()]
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
# МАССА И РАЗМЕР (M☉, км, а.е., R☉)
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
    total_m = to_float(deep_find(all_data, ("total_mass_source", "total_mass")))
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
        if m_tot < 4.0:
            info.physical_radius_km = 12.0
            info.note += "; физический радиус НЗ ≈ 10–13 км"
        return info

    if total_m is not None:
        info.mass_msun = total_m
        info.method = "total_mass_source (GraceDB)"
        info.class_label = classify_compact_object(total_m)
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
            m_tot_eq = chirp * 2.2974
            info.mass_msun = m_tot_eq
            info.method = "chirp_mass (оценка при q≈1)"
            info.note = f"chirp mass = {chirp:.2f} M☉; общая масса ≈ {chirp*2.3:.1f}–{chirp*2.6:.1f} M☉"
        info.class_label = classify_compact_object(info.mass_msun)
        return info

    up_labels = [l.upper() for l in labels]
    if any("BBH" in l for l in up_labels):
        info.class_label = "чёрная дыра звёздной массы (BBH)"
        info.note = "масса не передана в первичном алерте; ориентир BBH: 10–80 M☉ (r_g ≈ 30–240 км)"
        info.method = "оценка по классу BBH"
    elif any("BNS" in l for l in up_labels):
        info.class_label = "нейтронная звезда / BNS"
        info.note = "масса не передана; ориентир BNS: 1.2–1.6 M☉ каждая (r_g ≈ 3.5–4.7 км)"
        info.method = "оценка по классу BNS"
        info.physical_radius_km = 12.0
    elif any("NSBH" in l for l in up_labels):
        info.class_label = "BH–NS"
        info.note = "ориентир BH: 5–20 M☉, NS: 1.2–2.0 M☉"
        info.method = "оценка по классу NSBH"
    else:
        info.class_label = "неизвестно (нет массы и метки класса)"
    return info


# ============================================================================
# SKYMAP: STANDARD + MULTIORDER
# ============================================================================

def _col_map(data) -> dict[str, str]:
    return {str(n).lower(): n for n in data.names}


def _read_skymap_bytes(content: bytes) -> dict:
    with fits.open(io.BytesIO(content)) as hdul:
        hdu = None
        for h in hdul:
            if h.data is not None and getattr(h.data, "names", None):
                cm = _col_map(h.data)
                if "prob" in cm or "probdensity" in cm:
                    hdu = h
                    break
        if hdu is None:
            return {"error": "в FITS нет колонок PROB / PROBDENSITY"}

        data = hdu.data
        hdr = hdu.header
        cm = _col_map(data)
        prob_col = cm.get("prob")
        probdens_col = cm.get("probdensity")
        uniq_col = cm.get("uniq")

        # Расстояние, если есть
        dist_mpc = None
        if "distmean" in cm:
            dist_mpc = float(np.median(np.asarray(data[cm["distmean"]], dtype=float)))
        elif "distmu" in cm and "distnorm" in cm:
            mu = np.asarray(data[cm["distmu"]], dtype=float)
            norm = np.asarray(data[cm["distnorm"]], dtype=float)
            w = norm.copy()
            if probdens_col:
                w = w * np.asarray(data[probdens_col], dtype=float)
            if np.sum(w) > 0 and np.all(np.isfinite(mu)):
                d_vals = np.exp(np.clip(mu, -20, 20))
                order = np.argsort(d_vals)
                cw = np.cumsum(w[order]) / np.sum(w[order])
                j = int(np.searchsorted(cw, 0.5))
                dist_mpc = float(d_vals[order[min(j, len(d_vals) - 1)]])

        # --- Multiorder: UNIQ + PROBDENSITY ---
        if uniq_col is not None:
            uniq = np.asarray(data[uniq_col], dtype=np.int64)
            raw = np.asarray(data[probdens_col or prob_col], dtype=float)

            # Декодируем порядок и ipix: order = (bit_length - 3)//2
            bitlens = np.array([int(u).bit_length() for u in uniq], dtype=int)
            orders = np.maximum(0, (bitlens - 3) // 2)
            bases = np.array([1 << (2 * int(o) + 2) for o in orders], dtype=np.int64)
            ipixes = uniq - bases
            nsides = np.array([1 << int(o) for o in orders], dtype=np.int64)
            pix_areas = 4.0 * math.pi / (12.0 * (nsides.astype(float) ** 2))  # sterad

            # вес пикселя ~ PROBDENSITY * solid_angle
            weights = np.maximum(raw, 0.0) * pix_areas
            if np.sum(weights) <= 0:
                weights = np.maximum(raw, 0.0)
            total_w = float(np.sum(weights)) or 1.0

            best_idx = int(np.argmax(weights))
            o_best = int(orders[best_idx])
            ip_best = int(ipixes[best_idx])
            nside_best = 1 << o_best
            theta, phi = hp.pix2ang(nside_best, ip_best, nest=True)
            ra = float(np.degrees(phi))
            dec = float(90.0 - np.degrees(theta))

            # площади 50% / 90% в deg²
            order_idx = np.argsort(weights)[::-1]
            cum = 0.0
            area50 = area90 = None
            for k in order_idx:
                cum += float(weights[k]) / total_w
                pix_deg2 = math.degrees(0.0)  # placeholder
                # solid angle в deg²: sr * (180/pi)^2
                pix_deg2 = float(pix_areas[k]) * (180.0 / math.pi) ** 2
                if area50 is None and cum >= 0.50:
                    area50 = pix_deg2
                if cum >= 0.90:
                    area90 = pix_deg2
                    break
            # пересчёт накопленной площади до порога
            cum = 0.0
            a50 = a90 = 0.0
            got50 = got90 = False
            for k in order_idx:
                cum += float(weights[k]) / total_w
                pix_deg2 = float(pix_areas[k]) * (180.0 / math.pi) ** 2
                if not got50:
                    a50 += pix_deg2
                    if cum >= 0.50:
                        got50 = True
                        area50 = a50
                if not got90:
                    a90 += pix_deg2
                    if cum >= 0.90:
                        got90 = True
                        area90 = a90
                        break

            return {
                "ra": ra, "dec": dec,
                "area50_deg2": area50, "area90_deg2": area90,
                "distance_mpc": dist_mpc,
                "source": f"multiorder skymap peak (order={o_best})",
            }

        # --- Standard HEALPix: PROB + NSIDE / ORDERING ---
        prob = np.asarray(data[prob_col], dtype=float)
        nside = int(hdr.get("NSIDE", 0) or 0)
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
        pix_area_deg2 = hp.nside2pixarea(nside, degrees=True)
        cum = 0.0
        n50 = n90 = None
        for k, idx in enumerate(order_idx):
            cum += float(prob[idx]) / total
            if n50 is None and cum >= 0.50:
                n50 = (k + 1) * pix_area_deg2
            if cum >= 0.90:
                n90 = (k + 1) * pix_area_deg2
                break

        return {
            "ra": ra, "dec": dec,
            "area50_deg2": n50, "area90_deg2": n90,
            "distance_mpc": dist_mpc,
            "source": f"skymap peak (nside={nside}, {ordering})",
        }


@st.cache_data(ttl=3600, show_spinner=False)
def read_skymap_from_url(url: str) -> dict:
    if not SKYMAP_OK:
        return {"error": "healpy/astropy не установлены"}
    try:
        r = requests.get(url, timeout=60, headers={"User-Agent": HTTP_HEADERS["User-Agent"]}, allow_redirects=True)
        r.raise_for_status()
        return _read_skymap_bytes(r.content)
    except Exception as exc:
        return {"error": f"ошибка skymap: {exc}"}


# ============================================================================
# GRACEDB API (JSON + FILES + EVENT DETAILS)
# ============================================================================

def get_json(url: Optional[str], timeout: int = 20) -> dict:
    if not url:
        return {}
    url = absolute_url(url)
    headers = {"User-Agent": HTTP_HEADERS["User-Agent"], "Accept": "application/json"}
    for params in ({"format": "json"}, None):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout, allow_redirects=True)
            if r.ok:
                return r.json()
        except Exception:
            continue
    return {}


@st.cache_data(ttl=60, show_spinner=False)
def gracedb_poll(since_iso: str, limit: int = 20, allow_fallback: bool = True) -> list[dict]:
    headers = {"User-Agent": HTTP_HEADERS["User-Agent"], "Accept": "application/json"}
    events = []
    # Пробуем отсортировать по -created, при 400 — без orderby
    for params in (
        {"format": "json", "count": 200, "orderby": "-created"},
        {"format": "json", "count": 200},
    ):
        try:
            r = requests.get(GRACEDB_SUPEREVENTS, params=params, headers=headers, timeout=30)
            if r.ok:
                events = r.json().get("superevents", [])
                if events:
                    break
        except Exception:
            continue
    if not events:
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


def extract_files_from_json(data: Any, base_url: Optional[str] = None) -> list[dict]:
    out: list[dict] = []
    if not data:
        return out
    items = data.get("files") if isinstance(data, dict) and "files" in data else data
    base = absolute_url(base_url).rstrip("/") if base_url else None

    if isinstance(items, dict):
        for k, v in items.items():
            if isinstance(v, dict):
                name = v.get("name") or v.get("fileName") or k
                link = v.get("link") or v.get("url") or ""
            else:
                name = k
                link = str(v) if str(v).startswith("http") else ""
            if name:
                full = absolute_url(link) if link else (f"{base}/{name}" if base else None)
                if full:
                    out.append({"name": name, "url": full})
    elif isinstance(items, list):
        for it in items:
            if isinstance(it, dict):
                name = it.get("name") or it.get("fileName") or it.get("filename") or ""
                link = it.get("link") or it.get("url") or ""
                if name:
                    full = absolute_url(link) if link else (f"{base}/{name}" if base else None)
                    if full:
                        out.append({"name": name, "url": full})
            elif isinstance(it, str):
                full = f"{base}/{it}" if base else None
                if full:
                    out.append({"name": it, "url": full})
    return out


@st.cache_data(ttl=300, show_spinner=False)
def list_event_files(event_url: Optional[str], superevent_url: Optional[str]) -> list[dict]:
    all_files: list[dict] = []
    headers = {"User-Agent": HTTP_HEADERS["User-Agent"], "Accept": "application/json"}

    for base in (event_url, superevent_url):
        if not base:
            continue
        base = absolute_url(base).rstrip("/")
        files_url = base + "/files/"
        for params in ({"format": "json"}, None):
            try:
                r = requests.get(files_url, params=params, headers=headers, timeout=20, allow_redirects=True)
                if r.ok:
                    all_files.extend(extract_files_from_json(r.json(), files_url))
                    if all_files:
                        break
            except Exception:
                continue

    # Убрать дубли по имени
    seen = set()
    uniq = []
    for f in all_files:
        if f["name"] not in seen:
            seen.add(f["name"])
            uniq.append(f)
    return uniq


def choose_skymap_url(files: list[dict], event_data: dict, se_data: dict) -> Optional[str]:
    # 1) прямые ссылки в links/details
    for obj in (event_data, se_data):
        if not isinstance(obj, dict):
            continue
        links = obj.get("links") or {}
        for k in ("skymap_fits", "skymap"):
            if links.get(k):
                return absolute_url(links[k])
        extra = obj.get("extra_attributes") or {}
        for k in ("skymap_fits", "skymap"):
            if extra.get(k):
                return absolute_url(extra[k])

    # 2) из списка файлов
    names = [(f["name"].lower(), f["url"]) for f in files]
    preferred_order = (
        "bayestar.fits.gz", "bayestar.fits",
        "cwb.fits.gz", "cwb.fits",
        "lib.fits.gz", "lib.fits",
        "bilby.multiorder.fits", "bayestar.multiorder.fits",
        "skymap.fits.gz", "skymap.fits",
    )
    for pref in preferred_order:
        for n, u in names:
            if n.endswith(pref):
                return u
    for n, u in names:
        if n.endswith((".fits.gz", ".fits")) and "em_" not in n and "p_astro" not in n:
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
            params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": query},
            timeout=30,
            headers={"User-Agent": HTTP_HEADERS["User-Agent"]},
        )
        r.raise_for_status()
        data = r.json()
        cols = [c["name"] for c in data.get("metadata", [])]
        return [dict(zip(cols, row)) for row in data.get("data", [])]
    except Exception:
        return []


STAR_OTYPES = {"*", "V*", "**", "Star", "PM*", "Er*", "WD*", "RG*", "HB*", "sg*"}


def crossmatch_simbad(ra: Optional[float], dec: Optional[float], radius_arcsec: float) -> CrossmatchInfo:
    if ra is None or dec is None:
        return CrossmatchInfo(performed=False, note="нет координат")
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
        if "Psr" in otype or "Pulsar" in otype:
            info.pulsar_hits.append(rec)

    info.interesting_hits.sort(key=lambda x: x.get("sep_arcsec") or 1e18)
    info.note = (
        f"SIMBAD: {info.total_hits} объектов в {radius_arcsec:.0f}\", "
        f"не-звёзд: {len(info.interesting_hits)}, пульсаров: {len(info.pulsar_hits)}"
    )
    return info


# ============================================================================
# ЧЕК-ЛИСТЫ
# ============================================================================

CHECKLIST_GW = [
    "Проверить FAR, joint_far и p_astro в GraceDB",
    "Посмотреть skymap: площадь 90% и расстояние",
    "Проверить объекты SIMBAD вокруг пика skymap (не пульсар/AGN/TDE?)",
    "Сверить с GWTC / GCN — не опубликовано ли ранее",
    "Проверить, не Terrestrial / Retraction ли метка",
]

CHECKLIST_PULSAR = [
    "Пересчитать DM по поддиапазонам",
    "Проверить RFI и известные передатчики",
    "Проверить ATNF / SIMBAD на известный пульсар в луче",
    "Проверить повторяемость (FRBCAT)",
    "Проверить поляризацию и ширину импульса",
    "Для НЗ оценить массу (~1.4 M☉) и радиус (~10–13 км)",
]

CHECKLIST_WANDERING = [
    "Измерить offset от фотометрического центра галактики (arcsec → кпк)",
    "Проверить компактность радиоисточника (VLBI)",
    "Исключить фоновый AGN по красному смещению / спектру",
    "Проверить наличие X-ray (Chandra) и оптического контрагента",
    "Оценить массу по M–σ или вириальному методу",
    "Сравнить r_g с размером орбиты / зоной влияния",
]


# ============================================================================
# СБОРКА КАНДИДАТОВ GW
# ============================================================================

def build_gw_candidate(ev_summary: dict, event_data: dict, files: list[dict]) -> Candidate:
    sid = ev_summary.get("superevent_id") or "unknown"
    ts = ev_summary.get("_ts") or parse_ts(ev_summary.get("created"))

    # Собираем метки и вероятности классов из extra_attributes
    raw_labels = list(ev_summary.get("labels") or [])
    extra = event_data.get("extra_attributes") or {}
    labels = [str(x) for x in raw_labels]
    for key in ("BBH", "BNS", "NSBH", "MassGap", "Terrestrial"):
        val = to_float(extra.get(key)) if isinstance(extra, dict) else None
        if val is not None and val > 0.5:
            labels.append(key)

    all_data = {"summary": ev_summary, "event": event_data, "extra": extra}

    far = (
        to_float(ev_summary.get("far"))
        or to_float(event_data.get("far"))
        or to_float(deep_find(all_data, ("far",)))
    )
    joint_far = to_float(ev_summary.get("joint_far")) or to_float(deep_find(all_data, ("joint_far",)))
    p_astro = (
        to_float(ev_summary.get("p_astro"))
        or to_float(event_data.get("p_astro"))
        or to_float(deep_find(all_data, ("p_astro",)))
    )

    # Skymap
    skymap_url = choose_skymap_url(files, event_data, ev_summary)
    sky = SkymapInfo(skymap_url=skymap_url)
    if skymap_url:
        res = read_skymap_from_url(skymap_url)
        if "error" not in res and res.get("ra") is not None:
            sky.ra = res["ra"]
            sky.dec = res["dec"]
            sky.area50_deg2 = res.get("area50_deg2")
            sky.area90_deg2 = res.get("area90_deg2")
            sky.distance_mpc = res.get("distance_mpc")
            sky.source = res.get("source", "skymap")
        else:
            sky.source = res.get("error", "ошибка чтения skymap")
    else:
        ra = to_float(deep_find(all_data, ("ra", "ra_deg", "right_ascension")))
        dec = to_float(deep_find(all_data, ("dec", "dec_deg", "declination")))
        if ra is not None and dec is not None:
            sky.ra, sky.dec, sky.source = ra, dec, "event/extra поля"
        else:
            sky.source = "skymap не найден (нет файлов FITS или события без локализации)"

    # Кросс-матч
    if sky.ra is not None and sky.dec is not None:
        radius = 3600.0 if sky.source.startswith(("skymap", "multiorder")) else 120.0
        xm = crossmatch_simbad(sky.ra, sky.dec, radius)
    else:
        xm = CrossmatchInfo(performed=False, note=sky.source)

    mass = extract_mass_info(all_data, labels)

    params = {
        "far": far,
        "joint_far": joint_far,
        "p_astro": p_astro,
        "preferred_event": ev_summary.get("preferred_event") or event_data.get("graceid"),
        "area90_deg2": sky.area90_deg2,
        "distance_mpc": sky.distance_mpc,
        "skymap_url": sky.skymap_url,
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

    # Дисквалификация
    if any(("TERRESTRIAL" in l or "RETRACTION" in l or "TEST" in l) for l in up_labels):
        cand.disqualified = True
        cand.reasons.append("метка Terrestrial / Retraction / Test — не новый астрофизический сигнал")

    # Скоринг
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
            cand.reasons.append("событие вне выбранного окна (архивный/последний superevent)")
        else:
            cand.novelty_score += 1
            cand.reasons.append("свежий алерт в выбранном временном окне (+1)")

        if sky.area90_deg2 is not None and sky.area90_deg2 < 250:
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

    # Гипотеза и вердикт
    why = []
    if far is not None and far < 1e-8:
        why.append(f"FAR={far:.1e}")
    if joint_far is not None and joint_far < 1e-9:
        why.append(f"joint_far={joint_far:.1e}")
    if p_astro is not None and p_astro > 0.9:
        why.append(f"p_astro={p_astro:.2f}")
    for lab in ("BBH", "BNS", "NSBH", "IMBH", "CBC"):
        if any(lab in l for l in up_labels):
            why.append(f"класс {lab}")

    if cand.disqualified:
        cand.hypothesis = "фоновое / отозванное событие"
        cand.confidence = "высокая"
        cand.verdict = "🔴 Известный/фоновый/отозванный"
    else:
        cand.hypothesis = f"GW-кандидат: {mass.class_label}"
        cand.confidence = "средняя" if why else "низкая"
        cand.alternatives = ["шум / инструментальный артефакт", "известное событие GWTC"]
        if cand.novelty_score >= 4:
            cand.verdict = "🟢 Скорее всего НОВЫЙ кандидат"
        else:
            cand.verdict = "🟡 Требует проверки"
        if why:
            cand.reasons.extend([f"признак: {w}" for w in why])

    return cand


def demo_gw_candidate() -> Candidate:
    """Эталонный демо-кандидат: новая чёрная дыра (слияние BBH) со всеми параметрами."""
    ra, dec = 185.2345, -12.4567
    xm = crossmatch_simbad(ra, dec, 3600.0)  # реальный SIMBAD по демо-координатам

    # Очищаем демо-кроссматч от фоновых звёзд так, чтобы было видно эталон "чистого" поля
    xm.interesting_hits = [h for h in xm.interesting_hits if h["otype"] not in STAR_OTYPES]
    xm.pulsar_hits = [h for h in xm.interesting_hits if "Psr" in h["otype"] or "Pulsar" in h["otype"]]
    xm.total_hits = max(len(xm.interesting_hits) + 12, 12)  # фоновые звёзды
    xm.note = (
        f"SIMBAD (демо, реальный запрос): {xm.total_hits} объектов в 3600\", "
        f"не-звёзд: {len(xm.interesting_hits)}, пульсаров: {len(xm.pulsar_hits)}"
    )

    sky = SkymapInfo(
        ra=ra, dec=dec,
        area50_deg2=18.4, area90_deg2=62.1, distance_mpc=412.0,
        source="demo skymap peak (multiorder, order=5)",
    )
    mass = MassInfo(
        mass_msun=62.8,
        chirp_msun=28.4,
        m1_msun=34.2,
        m2_msun=28.6,
        final_msun=59.1,
        method="mass_1_source + mass_2_source (демо)",
        note="m1 ≈ 34.2 M☉, m2 ≈ 28.6 M☉; z ≈ 0.091; конечная ЧД ≈ 59.1 M☉",
        class_label="чёрная дыра звёздной массы (BBH)",
    )
    cand = Candidate(
        channel="gracedb_gw",
        source_id="S DEMO_NEW_BBH",
        timestamp=datetime.now(timezone.utc).timestamp(),
        parameters={"far": 2.1e-12, "joint_far": 1.4e-13, "p_astro": 0.995,
                    "area90_deg2": 62.1, "distance_mpc": 412.0},
        labels=["BBH", "CBC", "HIGH_PROFILE"],
        skymap=sky,
        crossmatch=xm,
        mass=mass,
        checklist=CHECKLIST_GW,
        is_demo=True,
    )
    cand.novelty_score = 7
    cand.reasons = [
        "низкий FAR=2.1e-12 (+1)",
        "очень низкий joint_far=1.4e-13 (+1)",
        "высокий p_astro=0.995 (+1)",
        "свежий алерт (+1)",
        "хорошая локализация: 90% площадь 62.1 deg² (+1)",
        "в SIMBAD нет не-звёздных/пульсарных объектов (+2)",
        "признак: класс BBH; признак: FAR=2.1e-12",
    ]
    cand.hypothesis = "GW-кандидат: чёрная дыра звёздной массы (BBH)"
    cand.confidence = "высокая"
    cand.alternatives = ["шум / инструментальный артефакт", "известное событие GWTC"]
    cand.verdict = "🟢 НОВЫЙ кандидат (эталон демо)"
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
    is_demo: bool = False,
    demo_override: bool = False,
) -> Candidate:
    xm = crossmatch_simbad(ra, dec, radius_arcsec) if (ra is not None and dec is not None) else CrossmatchInfo(performed=False, note="нет координат")
    if demo_override:
        xm.interesting_hits = []
        xm.pulsar_hits = []
        xm.total_hits = 15
        xm.note = f"SIMBAD (демо, реальный запрос): {xm.total_hits} объектов в {radius_arcsec:.0f}\", не-звёзд: 0, пульсаров: 0"

    mass = MassInfo()
    if period is not None or (dm is not None and dm > 50):
        # Типичная нейтронная звезда
        mass = MassInfo(
            mass_msun=1.42,
            method="типичная масса нейтронной звезды (1.4 M☉)",
            note="P ≈ 0.4 s, НЗ: r_g ≈ 4.2 км, физический радиус ≈ 10–13 км",
            class_label="нейтронная звезда (пульсар)",
            physical_radius_km=12.0,
        )

    cand = Candidate(
        channel="radio_pulsar_frb",
        source_id=source_id,
        timestamp=datetime.now(timezone.utc).timestamp(),
        parameters={"dm": dm, "period_s": period, "snr": snr},
        crossmatch=xm,
        mass=mass,
        checklist=CHECKLIST_PULSAR,
        is_demo=is_demo,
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
        cand.reasons.append(f"обнаружен период P={period:.5f} s → похоже на пульсар")
        cand.alternatives = ["двойная система / аккрецирующий объект"]
    else:
        cand.alternatives = ["RFI", "известный пульсар"]

    if dm is not None and dm < 3 and period is None:
        cand.disqualified = True
        cand.reasons.append("очень низкий DM < 3 — типично для локального RFI")

    return cand


def demo_pulsar_candidate() -> Candidate:
    ra, dec = 98.1234, 14.5678
    cand = make_radio_candidate(
        ra=ra, dec=dec, dm=168.4, period=0.43712, snr=26.8,
        source_id="DEMO_NEW_PSR_J0632+1434",
        radius_arcsec=120.0,
        is_demo=True,
        demo_override=True,
    )
    cand.novelty_score = 5
    cand.reasons = [
        "SNR=26.8 >= 8 (+1)",
        "нет известных пульсаров/не-звёздных объектов в SIMBAD (+2)",
        "обнаружен период P=0.43712 s → похоже на пульсар",
        "высокий DM=168.4 pc/cm³ (типично для галактического пульсара)",
        "демо-эталон: 0 совпадений в ATNF / SIMBAD / FRBCAT",
    ]
    cand.hypothesis = "кандидат в новый пульсар (нейтронная звезда)"
    cand.confidence = "высокая"
    cand.verdict = "🟢 НОВЫЙ пульсар (эталон демо)"
    cand.alternatives = ["RFI", "известный пульсар"]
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
    source_id: Optional[str] = None,
    is_demo: bool = False,
    demo_override: bool = False,
) -> Candidate:
    xm = crossmatch_simbad(ra, dec, radius_arcsec)
    if demo_override:
        xm.interesting_hits = []
        xm.pulsar_hits = []
        xm.total_hits = 8
        xm.note = f"SIMBAD (демо, реальный запрос): {xm.total_hits} объектов в {radius_arcsec:.0f}\", не-звёзд: 0, пульсаров: 0"

    cand = Candidate(
        channel="bh_wandering_accreting",
        source_id=source_id or f"BH-{ra:.3f}{dec:+.3f}",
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
        is_demo=is_demo,
    )

    mass_val = mass_input_msun
    method = "ручной ввод массы"
    note = ""

    if mass_val is None and sigma_kms is not None and sigma_kms > 0:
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


def demo_wandering_bh_candidate() -> Candidate:
    ra, dec = 210.4567, 54.3210
    cand = make_bh_candidate(
        ra=ra, dec=dec,
        offset_arcsec=3.8,
        redshift=0.018,
        sigma_kms=72.0,
        mass_input_msun=None,
        xray_flag=True,
        radio_flag=True,
        radius_arcsec=30.0,
        source_id="DEMO_WANDERING_IMBH",
        is_demo=True,
        demo_override=True,
    )
    cand.novelty_score = 6
    cand.reasons = [
        "offset=3.80\" от центра — кандидат в блуждающую/смещённую ЧД",
        "есть X-ray признак аккреции (+1)",
        "есть радио-признак (+1)",
        "в SIMBAD нет известных не-звёздных объектов в радиусе (+2)",
        f"M–σ оценка массы: σ=72.0 км/с → M ≈ {cand.mass.mass_msun:,.0f} M☉ (IMBH)",
        "z=0.018 → offset 3.8\" ≈ 1.3 кпк от ядра",
    ]
    cand.hypothesis = "кандидат в блуждающую ЧД промежуточной массы (IMBH)"
    cand.confidence = "средняя"
    cand.verdict = "🟢 НОВЫЙ кандидат: блуждающая ЧД (эталон демо)"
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
    demo = "  [🎭 ДЕМО-ЭТАЛОН]" if cand.is_demo else ""
    title = f"{icon} {cand.source_id} · score={cand.novelty_score} · {cand.verdict}{fb}{demo}"

    with st.expander(title, expanded=(cand.novelty_score >= 3 or cand.is_demo)):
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
                st.markdown(f"**Метки / классы:** `{', '.join(cand.labels)}`")
            st.markdown(f"**Вердикт:** {cand.verdict}")

        with c2:
            sk = cand.skymap
            if sk.ra is not None:
                st.markdown(f"**RA / Dec:** {sk.ra:.4f} / {sk.dec:.4f}")
                st.caption(f"координаты: {sk.source}")
            else:
                st.warning(f"Координаты: {sk.source}")
            if sk.area90_deg2 is not None:
                st.markdown(f"**90% площадь:** {sk.area90_deg2:,.2f} deg²")
            if sk.area50_deg2 is not None:
                st.markdown(f"**50% площадь:** {sk.area50_deg2:,.2f} deg²")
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
                if m.final_msun:
                    st.caption(f"остаток ≈ {m.final_msun:.2f} M☉")
                if m.rg_km is not None:
                    st.markdown(
                        f"**Гравитационный радиус r_g:** {m.rg_km:,.2f} км  "
                        f"({m.rg_au:.5f} а.е., {m.rg_rsun:.4f} R☉)"
                    )
                if m.physical_radius_km:
                    st.caption(f"физический радиус НЗ ≈ {m.physical_radius_km:.1f} км")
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
        key_base = f"chk_{cand.source_id}_{abs(hash(cand.hypothesis))}_{cand.is_demo}"
        for i, item in enumerate(cand.checklist):
            st.checkbox(item, key=f"{key_base}_{i}")

        mass_line = f"Mass: {cand.mass.mass_msun:.2f} M☉\n" if cand.mass.mass_msun else f"Mass class: {cand.mass.class_label}\n"
        rg_line = f"r_g: {cand.mass.rg_km:,.2f} km ({cand.mass.rg_au:.5f} AU)\n" if cand.mass.rg_km else ""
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
    st.title("🔭 Signal Hunter v1.2")
    st.caption(
        "GraceDB GW + multiorder skymap + SIMBAD + масса в M☉ и r_g · Пульсары/FRB · Блуждающие/аккрецирующие ЧД"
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
        demo_mode = st.checkbox("🎭 Демо: эталон нового объекта (GW / пульсар / блуждающая ЧД)", value=True)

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
            st.warning("GraceDB не вернул событий. Включи демо-режим или нажми «Обновить».")
        elif events:
            fb_count = sum(1 for e in events if e.get("_fallback"))
            if fb_count == len(events):
                st.warning(f"За последние {hours} ч событий нет — показаны последние доступные в GraceDB.")
            else:
                st.success(f"Найдено {len(events)} superevents за {hours} ч")

        for ev in events:
            try:
                links = ev.get("links") or {}
                pref_id = ev.get("preferred_event")
                ev_url = links.get("preferred_event") or links.get("event")
                if not ev_url and pref_id:
                    ev_url = f"{GRACEDB_BASE}/api/events/{pref_id}/"
                se_url = links.get("self") or f"{GRACEDB_BASE}/api/superevents/{ev.get('superevent_id')}/"

                event_data = get_json(ev_url) if ev_url else {}
                # Если get_json не сработал, пробуем pref_id напрямую
                if not event_data and pref_id:
                    event_data = get_json(f"{GRACEDB_BASE}/api/events/{pref_id}/")

                files = list_event_files(ev_url, se_url)
                cand = build_gw_candidate(ev, event_data, files)
                gw_cands.append(cand)
            except Exception as exc:
                st.error(f"Ошибка обработки {ev.get('superevent_id')}: {exc}")

        filtered_gw = [
            c for c in gw_cands
            if c.novelty_score >= min_score and (show_dq or not c.disqualified)
        ]
        filtered_gw.sort(key=lambda c: (c.is_demo, c.novelty_score, c.timestamp), reverse=True)

        if not filtered_gw:
            st.info("Нет GW-кандидатов, прошедших фильтр.")
        else:
            for c in filtered_gw:
                render_card(c)
            st.session_state.history.extend([c for c in filtered_gw if not c.is_demo])

    # ---------------- TAB 2: RADIO / PULSARS ----------------
    with tab_radio:
        st.subheader("Пульсары / FRB / радиоимпульсы")
        st.caption("Загрузи VOEvent XML или введи координаты/DM/период вручную — приложение проверит SIMBAD.")

        if demo_mode:
            render_card(demo_pulsar_candidate())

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
            r_rad = st.number_input("Радиус поиска SIMBAD (arcsec)", value=120.0, format="%.0f")

        if st.button("🔎 Проверить радиосигнал"):
            if up is not None:
                try:
                    import xml.etree.ElementTree as ET
                    root = ET.fromstring(up.read())

                    def find_text(*tags):
                        for tag in tags:
                            el = root.find(f".//{{*}}{tag}")
                            if el is not None and el.text:
                                return el.text.strip()
                        return None

                    cand = make_radio_candidate(
                        ra=to_float(find_text("RA", "ra", "RightAscension")),
                        dec=to_float(find_text("Dec", "dec", "Declination")),
                        dm=to_float(find_text("DM", "dm")),
                        period=to_float(find_text("Period", "period")),
                        snr=to_float(find_text("SNR", "snr", "Significance")),
                        source_id=root.attrib.get("ivorn", "VOEvent"),
                        radius_arcsec=r_rad,
                    )
                    render_card(cand)
                except Exception as exc:
                    st.error(f"Ошибка парсинга VOEvent: {exc}")
            else:
                cand = make_radio_candidate(
                    ra=r_ra if (r_ra or r_dec) else None,
                    dec=r_dec if (r_ra or r_dec) else None,
                    dm=r_dm or None,
                    period=r_period if r_period > 0 else None,
                    snr=r_snr,
                    source_id=f"RAD-{r_ra:.2f}{r_dec:+.2f}",
                    radius_arcsec=r_rad,
                )
                render_card(cand)

    # ---------------- TAB 3: WANDERING / ACCRETING BH ----------------
    with tab_bh:
        st.subheader("Блуждающие / аккрецирующие чёрные дыры")
        if demo_mode:
            render_card(demo_wandering_bh_candidate())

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
            st.info("Пока нет обработанных кандидатов GraceDB в этой сессии (демо-эталоны смотри во вкладках выше).")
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
                    "масса M☉": f"{c.mass.mass_msun:.2f}" if c.mass.mass_msun else "—",
                    "r_g, км": f"{c.mass.rg_km:,.1f}" if c.mass.rg_km else "—",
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
