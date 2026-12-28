"""
Signal Hunter v1.7 — реальный GraceDB + skymap + SIMBAD + GWTC + рабочий звук GWOSC (8 c вокруг слияния).
Все технические фразы сопровождаются пояснением простыми словами в скобках.
Без нейросети. Без выдуманных координат/масс/звуков.
"""

from __future__ import annotations

import io
import json
import math
import re
import wave
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Any, Optional

import requests
import streamlit as st

try:
    import numpy as np
    from astropy.io import fits
    import healpy as hp
    from scipy.signal import butter, sosfiltfilt
    import h5py
    SKYMAP_OK = True
    AUDIO_LIBS_OK = True
except Exception:
    SKYMAP_OK = False
    AUDIO_LIBS_OK = False
    np = None
    fits = None
    hp = None

GM_SUN_OVER_C2_KM = 1.476625
SCHWARZSCHILD_KM_PER_MSUN = 2.0 * GM_SUN_OVER_C2_KM
AU_KM = 149_597_870.7
RSUN_KM = 695_700.0

GRACEDB_BASE = "https://gracedb.ligo.org"
GRACEDB_SUPEREVENTS = f"{GRACEDB_BASE}/api/superevents/"
SIMBAD_TAP = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"
GWTC_JSON = "https://gwosc.org/eventapi/json/GWTC/"

HEADERS = {
    "User-Agent": "SignalHunter/1.7 (astrophysics tool)",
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
    physical_radius_km: Optional[float] = None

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
    source: str = "не найден"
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
class ReferenceAudio:
    available: bool = False
    wav_bytes: Optional[bytes] = None
    ref_name: str = ""
    ref_class: str = ""
    source: str = ""
    warning: str = ""
    debug: str = ""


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
    in_gwtc: bool = False
    grace_url: str = ""
    debug_files: list[str] = field(default_factory=list)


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
        return datetime.strptime(str(s)[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    except Exception:
        return 0.0


def to_float(x: Any) -> Optional[float]:
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, dict):
        for k in ("best", "value", "median", "mean"):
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


def masses_from_chirp(chirp: float, q: float) -> tuple[float, float]:
    q = max(0.05, min(1.0, q))
    eta = q / (1.0 + q) ** 2
    m_tot = chirp / (eta ** 0.6)
    m1 = m_tot / (1.0 + q)
    m2 = q * m1
    return m1, m2


def classify_compact_object(mass_msun: Optional[float]) -> str:
    if mass_msun is None:
        return "неизвестно (нет массы в JSON)"
    if mass_msun < 2.2:
        return "нейтронная звезда / BNS"
    if mass_msun < 100.0:
        return "чёрная дыра звёздной массы (BBH / BH-NS)"
    if mass_msun < 1.0e5:
        return "чёрная дыра промежуточной массы (IMBH)"
    return "сверхмассивная чёрная дыра (SMBH)"


def extract_mass_info(all_data: dict, labels: list[str]) -> MassInfo:
    m1 = to_float(deep_find(all_data, ("mass_1_source", "mass1_source")))
    m2 = to_float(deep_find(all_data, ("mass_2_source", "mass2_source")))
    chirp = to_float(deep_find(all_data, ("chirp_mass_source", "chirp_mass", "mchirp")))
    final_m = to_float(deep_find(all_data, ("final_mass_source", "final_mass")))
    q = to_float(deep_find(all_data, ("mass_ratio",)))
    z = to_float(deep_find(all_data, ("redshift",))) or 0.0

    info = MassInfo(chirp_msun=chirp, final_msun=final_m)

    if m1 is not None and m2 is not None:
        info.m1_msun, info.m2_msun = m1, m2
        info.mass_msun = m1 + m2
        info.method = "mass_1_source + mass_2_source (реальные поля GraceDB)"
        info.note = f"m1 ≈ {m1:.2f} M☉, m2 ≈ {m2:.2f} M☉"
        if chirp is None:
            info.chirp_msun = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
        info.class_label = classify_compact_object(info.mass_msun)
        if info.mass_msun < 4.0:
            info.physical_radius_km = 12.0
            info.note += "; физический радиус НЗ ≈ 10–13 км"
        return info

    if chirp is not None:
        if q is not None and 0 < q <= 1:
            m1f, m2f = masses_from_chirp(chirp, q)
            info.m1_msun = m1f / (1 + z) if z else m1f
            info.m2_msun = m2f / (1 + z) if z else m2f
            info.mass_msun = info.m1_msun + info.m2_msun
            info.method = f"chirp_mass_source + mass_ratio={q:.2f}"
            info.note = f"m1 ≈ {info.m1_msun:.2f} M☉, m2 ≈ {info.m2_msun:.2f} M☉"
        else:
            info.mass_msun = None
            info.method = "chirp_mass_source без mass_ratio"
            info.note = f"chirp mass = {chirp:.2f} M☉; индивидуальные массы без q не восстанавливаются"
        info.class_label = classify_compact_object(info.mass_msun)
        return info

    up = [l.upper() for l in labels]
    if any("BBH" in l for l in up):
        info.class_label = "чёрная дыра звёздной массы (BBH по метке)"
        info.note = "точных масс нет в JSON события"
    elif any("BNS" in l for l in up):
        info.class_label = "нейтронная звезда / BNS (по метке)"
        info.note = "точных масс нет в JSON события"
    elif any("NSBH" in l for l in up):
        info.class_label = "BH–NS (по метке)"
        info.note = "точных масс нет в JSON события"
    return info


# ============================================================================
# SKYMAP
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

        if uniq_col is not None:
            uniq = np.asarray(data[uniq_col], dtype=np.int64)
            raw = np.asarray(data[probdens_col or prob_col], dtype=float)

            bitlens = np.array([int(u).bit_length() for u in uniq], dtype=int)
            orders = np.maximum(0, (bitlens - 3) // 2)
            bases = np.array([1 << (2 * int(o) + 2) for o in orders], dtype=np.int64)
            ipixes = uniq - bases
            nsides = np.array([1 << int(o) for o in orders], dtype=np.int64)
            pix_areas = 4.0 * math.pi / (12.0 * (nsides.astype(float) ** 2))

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

            order_idx = np.argsort(weights)[::-1]
            cum = 0.0
            a50 = a90 = 0.0
            got50 = got90 = False
            area50 = area90 = None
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
        r = requests.get(url, timeout=60, headers={"User-Agent": HEADERS["User-Agent"]}, allow_redirects=True)
        r.raise_for_status()
        return _read_skymap_bytes(r.content)
    except Exception as exc:
        return {"error": f"ошибка skymap: {exc}"}


# ============================================================================
# GRACEDB
# ============================================================================

def get_json(url: Optional[str], timeout: int = 20) -> dict:
    if not url:
        return {}
    url = absolute_url(url)
    for params in ({"format": "json"}, None):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout, allow_redirects=True)
            if r.ok:
                return r.json()
        except Exception:
            continue
    return {}


@st.cache_data(ttl=60, show_spinner=False)
def gracedb_poll(since_iso: str, limit: int = 20, allow_fallback: bool = True) -> list[dict]:
    try:
        r = requests.get(GRACEDB_SUPEREVENTS, params={"format": "json", "count": 200}, headers=HEADERS, timeout=30)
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
                link = v.get("link") or v.get("url") or v.get("self") or ""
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
                link = it.get("link") or it.get("url") or it.get("self") or ""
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
    for base in (event_url, superevent_url):
        if not base:
            continue
        base = absolute_url(base).rstrip("/")
        files_url = base + "/files/"
        for params in ({"format": "json"}, None):
            try:
                r = requests.get(files_url, params=params, headers=HEADERS, timeout=20, allow_redirects=True)
                if r.ok:
                    all_files.extend(extract_files_from_json(r.json(), files_url))
                    if all_files:
                        break
            except Exception:
                continue
    seen = set()
    uniq = []
    for f in all_files:
        if f["name"] not in seen:
            seen.add(f["name"])
            uniq.append(f)
    return uniq


def choose_skymap_url(files: list[dict], event_data: dict, se_data: dict) -> Optional[str]:
    for obj in (event_data, se_data):
        if not isinstance(obj, dict):
            continue
        links = obj.get("links") or {}
        for k in ("skymap_fits", "skymap"):
            if links.get(k):
                return absolute_url(links[k])

    candidates = []
    for f in files:
        n = f["name"].lower()
        if ".fits" in n and any(x in n for x in ("bayestar", "cwb", "lib", "skymap", "multiorder")):
            candidates.append((n, f["url"]))

    priority = ("bayestar.multiorder", "bayestar.fits", "cwb.fits", "lib.fits", "skymap.fits")
    for pref in priority:
        for n, u in candidates:
            if pref in n:
                return u
    if candidates:
        return candidates[0][1]
    for f in files:
        if ".fits" in f["name"].lower():
            return f["url"]
    return None


# ============================================================================
# SIMBAD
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
            headers={"User-Agent": HEADERS["User-Agent"]},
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
    info = CrossmatchInfo(performed=True, radius_arcsec=radius_arcsec, total_hits=len(hits))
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
# GWTC
# ============================================================================

@st.cache_data(ttl=86400, show_spinner=False)
def gwtc_event_names() -> set[str]:
    try:
        r = requests.get(GWTC_JSON, headers=HEADERS, timeout=30)
        if r.ok:
            data = r.json()
            events = data.get("events") or {}
            names = set()
            for k, v in events.items():
                names.add(k.upper())
                gn = (v.get("name") or "").upper()
                if gn:
                    names.add(gn)
                for gid in (v.get("graceid"), v.get("superevent_id")):
                    if gid:
                        names.add(str(gid).upper())
            return names
    except Exception:
        pass
    return set()


def is_in_gwtc(sid: str, pref_id: Optional[str]) -> bool:
    names = gwtc_event_names()
    if not names:
        return False
    for x in (sid, pref_id):
        if x and str(x).upper() in names:
            return True
    return False


# ============================================================================
# РЕАЛЬНЫЙ ЗВУК GWOSC (v1.7: динамический поиск ссылок + 8 секунд вокруг слияния)
# ============================================================================

def pcm16_wav_bytes(samples: Any, rate: int) -> bytes:
    s = np.clip(samples, -1.0, 1.0)
    pcm = (s * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _extract_strain_and_meta(content: bytes, url: str) -> tuple[Optional[Any], Optional[int], Optional[float], str]:
    try:
        with h5py.File(io.BytesIO(content), "r") as f:
            strain = None
            if "strain/Strain" in f:
                strain = np.asarray(f["strain/Strain"], dtype=float)
            else:
                def _visit(name, obj):
                    nonlocal strain
                    if strain is None and isinstance(obj, h5py.Dataset) and obj.ndim == 1:
                        if "strain" in name.lower() or name.endswith("Strain"):
                            strain = np.asarray(obj[...], dtype=float)
                f.visititems(_visit)

            if strain is None or len(strain) < 1000:
                return None, None, None, "в HDF5 не найден 1D strain dataset"

            fs = None
            for key in ("meta/Detector/sample_rate", "meta/sample_rate", "meta/GPS/sample_rate"):
                if key in f:
                    try:
                        fs = int(round(float(f[key][()])))
                        if fs > 0:
                            break
                    except Exception:
                        pass
            if fs is None:
                low = url.lower()
                if "_16_" in low or "16384" in low:
                    fs = 16384
                else:
                    fs = 4096

            gps_start = None
            for key in ("meta/GPSstart", "meta/GPS/start", "meta/start_time"):
                if key in f:
                    try:
                        gps_start = float(f[key][()])
                        break
                    except Exception:
                        pass

            return strain, fs, gps_start, ""
    except Exception as exc:
        return None, None, None, f"HDF5 ошибка: {exc}"


def _strain_to_wav_around_merger(strain: Any, fs: int, gps_start: Optional[float], gps_merger: Optional[float]) -> bytes:
    n = len(strain)
    if gps_start is not None and gps_merger is not None:
        offset_sec = gps_merger - gps_start
    else:
        offset_sec = (n / float(fs)) / 2.0

    # 6 секунд до слияния + 2 секунды после = 8 секунд
    start_sec = max(0.0, offset_sec - 6.0)
    end_sec = min(n / float(fs), offset_sec + 2.0)
    a = int(start_sec * fs)
    b = int(end_sec * fs)
    if b - a < int(2.0 * fs):
        a = max(0, n // 2 - int(3.0 * fs))
        b = min(n, n // 2 + int(3.0 * fs))
    seg = strain[a:b].copy()

    if len(seg) < 1000:
        seg = strain.copy()

    seg = seg - np.mean(seg)

    nyq = fs / 2.0
    low = max(5.0, 35.0) / nyq
    high = min(0.95, 350.0 / nyq)
    if low < high < 1.0:
        sos = butter(4, [low, high], btype="bandpass", output="sos")
        try:
            seg = sosfiltfilt(sos, seg)
        except Exception:
            pass

    fade_n = min(len(seg) // 4, int(0.25 * fs))
    if fade_n > 10:
        ramp = np.linspace(0.0, 1.0, fade_n)
        seg[:fade_n] *= ramp
        seg[-fade_n:] *= ramp[::-1]

    scale = float(np.percentile(np.abs(seg), 99.5))
    if scale <= 0:
        scale = float(np.max(np.abs(seg))) or 1.0
    seg = seg / scale

    target_fs = 16000
    if fs > target_fs:
        ratio = fs / float(target_fs)
        new_len = int(len(seg) / ratio)
        idx = np.linspace(0, len(seg) - 1, new_len)
        seg = np.interp(idx, np.arange(len(seg)), seg)
        fs_out = target_fs
    else:
        fs_out = fs

    return pcm16_wav_bytes(seg, fs_out)


def _find_urls_in_json(obj: Any) -> list[str]:
    urls: list[str] = []
    if isinstance(obj, dict):
        for v in obj.values():
            urls.extend(_find_urls_in_json(v))
    elif isinstance(obj, list):
        for v in obj:
            urls.extend(_find_urls_in_json(v))
    elif isinstance(obj, str) and obj.startswith("http"):
        urls.append(obj)
    return urls


@st.cache_data(ttl=86400, show_spinner=False)
def gwtc_event_detail(name: str) -> dict:
    for url in (
        f"https://gwosc.org/eventapi/json/event/{name}/",
        f"https://gwosc.org/eventapi/json/{name}/",
    ):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            if r.ok:
                return r.json()
        except Exception:
            continue
    return {}


@st.cache_data(ttl=86400, show_spinner=False)
def locate_strain_urls(name: str) -> list[str]:
    urls: list[str] = []

    # 1) /locate/event/ — официальный локатор GWOSC
    for det in ("H1", "L1", "V1"):
        for dur in (32, 4, 16):
            try:
                r = requests.get(
                    f"https://gwosc.org/locate/event/{name}",
                    params={"detector": det, "duration": dur, "sampling_rate": 4096},
                    headers={"User-Agent": HEADERS["User-Agent"]},
                    timeout=25,
                )
                if r.ok and r.text.strip():
                    for line in r.text.splitlines():
                        line = line.strip()
                        if line.startswith("http") and line not in urls:
                            urls.append(line)
                    if urls:
                        return urls
            except Exception:
                continue

    # 2) ищем .hdf5 / .gwf / .wav / .mp3 в JSON события
    detail = gwtc_event_detail(name)
    for u in _find_urls_in_json(detail):
        low = u.lower()
        if any(ext in low for ext in (".hdf5", ".gwf", ".wav", ".mp3", ".ogg")) and u not in urls:
            urls.append(u)

    return urls


REFERENCE_META = {
    "BNS": {"name": "GW170817", "label": "подтверждённое слияние нейтронных звёзд (BNS)"},
    "IMBH": {"name": "GW190521", "label": "подтверждённое слияние с образованием IMBH"},
    "BBH": {"name": "GW150914", "label": "подтверждённое слияние чёрных дыр звёздной массы (BBH)"},
}


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_reference_wav(category: str) -> dict:
    if not AUDIO_LIBS_OK:
        return {"error": "scipy/h5py/numpy не установлены"}

    meta = REFERENCE_META.get(category) or REFERENCE_META["BBH"]
    name = meta["name"]
    label = meta["label"]

    detail = gwtc_event_detail(name)
    gps_merger = to_float(deep_find(detail, ("GPS", "gps", "merger_gps")))

    urls = locate_strain_urls(name)
    if not urls:
        return {
            "error": f"GWOSC не вернул ссылки на strain для {name}",
            "ref_name": name,
            "ref_class": label,
        }

    errors: list[str] = []
    for url in urls:
        low = url.lower()
        if any(ext in low for ext in (".wav", ".mp3", ".ogg")):
            try:
                r = requests.get(url, headers=HEADERS, timeout=40, allow_redirects=True)
                if r.ok and len(r.content) > 1000:
                    return {
                        "wav_bytes": r.content if low.endswith(".wav") else None,
                        "ref_name": name,
                        "ref_class": label,
                        "url": url,
                        "debug": f"OK: прямой аудиофайл {url}",
                    }
            except Exception as exc:
                errors.append(f"{url} -> {exc}")
            continue

        try:
            r = requests.get(url, headers=HEADERS, timeout=60, allow_redirects=True)
            if not r.ok:
                errors.append(f"{url} -> HTTP {r.status_code}")
                continue
            strain, fs, gps_start, err = _extract_strain_and_meta(r.content, url)
            if err or strain is None or fs is None:
                errors.append(f"{url} -> {err}")
                continue
            wav = _strain_to_wav_around_merger(strain, fs, gps_start, gps_merger)
            return {
                "wav_bytes": wav,
                "ref_name": name,
                "ref_class": label,
                "url": url,
                "debug": f"OK: {name}, 8 c вокруг слияния, {fs} Hz -> WAV {len(wav)} B",
            }
        except Exception as exc:
            errors.append(f"{url} -> {exc}")

    return {
        "error": "Не удалось получить эталонный звук. " + " | ".join(errors[:3]),
        "ref_name": name,
        "ref_class": label,
    }


def pick_reference_category(cand: Candidate) -> str:
    key = (cand.mass.class_label or "").lower()
    if "bns" in key or "нейтрон" in key:
        return "BNS"
    if "imbh" in key or "промежуточн" in key:
        return "IMBH"
    return "BBH"


def get_reference_audio_for_candidate(cand: Candidate) -> ReferenceAudio:
    cat = pick_reference_category(cand)
    res = fetch_reference_wav(cat)
    if "error" in res:
        return ReferenceAudio(
            available=False,
            ref_name=res.get("ref_name", ""),
            ref_class=res.get("ref_class", ""),
            source="GWOSC",
            warning=(
                f"Эталонный звук {res.get('ref_name', cat)} сейчас недоступен: {res['error']}. "
                "(простыми словами: сервер с записями сейчас не отдал файл, и мы принципиально не включаем поддельный звук)"
            ),
            debug=res["error"],
        )

    return ReferenceAudio(
        available=True,
        wav_bytes=res["wav_bytes"],
        ref_name=res["ref_name"],
        ref_class=res["ref_class"],
        source=f"GWOSC ({res['url']}), полоса 35–350 Гц, 8 c вокруг слияния",
        warning=(
            f"⚠️ Это НЕ звук кандидата {cand.source_id}. "
            f"У нового кандидата ещё нет собственной опубликованной записи. "
            f"Ниже — sonification реальных данных подтверждённого похожего объекта: "
            f"{res['ref_name']} ({res['ref_class']}). Это эталон для сравнения. "
            f"(простыми словами: мы берём настоящие колебания от похожего уже доказанного столкновения, "
            f"переводим их в слышимый звук и честно подписываем, что это образец, а не запись самого нового кандидата)"
        ),
        debug=res["debug"],
    )


# ============================================================================
# КЛАССИФИКАЦИЯ / КАНДИДАТ
# ============================================================================

CHECKLIST_GW = [
    "Проверить FAR, joint_far и p_astro в GraceDB (простыми словами: убедиться, что сигнал не случайный шум и не земная помеха)",
    "Проверить, что skymap FITS реально скачан и разобран (простыми словами: убедиться, что карта неба с местом события действительно загрузилась и открылась)",
    "Проверить объекты SIMBAD вокруг пика skymap (простыми словами: посмотреть в справочнике, нет ли в этом месте уже известных звёзд, галактик или пульсаров)",
    "Сверить с GWTC / GCN — не опубликовано ли ранее (простыми словами: проверить, не открывали ли это событие раньше и не записали ли его в официальный каталог)",
    "Проверить, нет ли метки Terrestrial / Retraction / MDC (простыми словами: убедиться, что событие не помечено как земная помеха, отмена или тестовые данные)",
]

CLASS_EXPLAIN = {
    "чёрная дыра звёздной массы": (
        "Слияние чёрных дыр звёздной массы (BBH / BH-NS). "
        "Сигнал — чирп: частота и амплитуда растут к моменту слияния. "
        "r_g порядка десятков–сотен км. "
        "(простыми словами: две тяжёлые чёрные дыры кружились друг вокруг друга всё быстрее, а потом столкнулись и слились в одну, а детекторы поймали дрожь пространства от этого)"
    ),
    "нейтронная звезда": (
        "Нейтронная звезда / слияние BNS. Массы ~1.2–2 M☉, "
        "физический радиус ~10–13 км, r_g ~4 км. "
        "(простыми словами: столкнулись две сверхплотные нейтронные звезды размером с небольшой город каждая — это как две огромные космические бомбы, сжатые в 12 километров)"
    ),
    "промежуточной массы": (
        "Чёрная дыра промежуточной массы (IMBH, 10²–10⁵ M☉). "
        "r_g от сотен до миллионов км; часто ищут по смещению от ядра. "
        "(простыми словами: чёрная дыра средней массы — намного тяжелее обычных звёздных, но меньше гигантских в центрах галактик; такие встречаются редко)"
    ),
}


def build_gw_candidate(ev_summary: dict, event_data: dict, files: list[dict]) -> Candidate:
    sid = ev_summary.get("superevent_id") or "unknown"
    ts = ev_summary.get("_ts") or parse_ts(ev_summary.get("created"))

    raw_labels = list(ev_summary.get("labels") or [])
    extra = event_data.get("extra_attributes") or {}
    labels = [str(x) for x in raw_labels]
    if isinstance(extra, dict):
        for key in ("BBH", "BNS", "NSBH", "MassGap", "Terrestrial"):
            val = to_float(extra.get(key))
            if val is not None and val > 0.5 and key not in labels:
                labels.append(key)

    all_data = {"summary": ev_summary, "event": event_data, "extra": extra}
    far = to_float(ev_summary.get("far")) or to_float(event_data.get("far")) or to_float(deep_find(all_data, ("far",)))
    joint_far = to_float(ev_summary.get("joint_far")) or to_float(deep_find(all_data, ("joint_far",)))
    p_astro = to_float(ev_summary.get("p_astro")) or to_float(event_data.get("p_astro")) or to_float(deep_find(all_data, ("p_astro",)))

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
            sky.source = "skymap FITS не найден в файлах события (реальные координаты отсутствуют)"

    if sky.ra is not None and sky.dec is not None:
        radius = 3600.0 if sky.source.startswith(("skymap", "multiorder")) else 120.0
        xm = crossmatch_simbad(sky.ra, sky.dec, radius)
    else:
        xm = CrossmatchInfo(performed=False, note=sky.source)

    mass = extract_mass_info(all_data, labels)
    pref_id = ev_summary.get("preferred_event") or event_data.get("graceid")
    in_gwtc = is_in_gwtc(sid, pref_id)

    cand = Candidate(
        channel="gracedb_gw",
        source_id=sid,
        timestamp=ts,
        parameters={
            "far": far,
            "joint_far": joint_far,
            "p_astro": p_astro,
            "preferred_event": pref_id,
            "area90_deg2": sky.area90_deg2,
            "distance_mpc": sky.distance_mpc,
            "skymap_url": sky.skymap_url,
        },
        labels=labels,
        skymap=sky,
        crossmatch=xm,
        mass=mass,
        is_fallback=bool(ev_summary.get("_fallback")),
        in_gwtc=in_gwtc,
        grace_url=f"{GRACEDB_BASE}/superevents/{sid}/view/",
        checklist=CHECKLIST_GW,
        debug_files=[f["name"] for f in files],
    )

    up = [l.upper() for l in labels]
    bad_markers = ("TERRESTRIAL", "RETRACTION", "TEST", "MDC", "MOCK", "INJECTION")
    if any(any(m in l for m in bad_markers) for l in up):
        cand.disqualified = True
        cand.reasons.append(
            "метка Terrestrial / Retraction / Test / MDC — не реальный новый сигнал "
            "(простыми словами: это пометили как земную помеху, отмену или тестовые данные, а не настоящий космический объект)"
        )

    if in_gwtc and not cand.disqualified:
        cand.reasons.append(
            "событие уже присутствует в каталоге GWTC — это известное событие "
            "(простыми словами: его уже открывали раньше и внесли в официальный список, так что новым оно не является)"
        )

    if not cand.disqualified:
        if far is not None and far < 1e-7:
            cand.novelty_score += 1
            cand.reasons.append(
                f"низкий FAR={far:.2e} (+1) "
                "(простыми словами: вероятность, что такой сигнал возник случайно от шума, очень маленькая — значит, он похож на настоящий)"
            )
        if joint_far is not None and joint_far < 1e-8:
            cand.novelty_score += 1
            cand.reasons.append(
                f"очень низкий joint_far={joint_far:.2e} (+1) "
                "(простыми словами: даже совместная проверка несколькими детекторами говорит, что это почти наверняка не случайность)"
            )
        if p_astro is not None and p_astro > 0.9:
            cand.novelty_score += 1
            cand.reasons.append(
                f"высокий p_astro={p_astro:.2f} (+1) "
                "(простыми словами: по оценке системы, почти наверняка сигнал пришёл из космоса, а не от земной техники)"
            )
        if cand.is_fallback:
            cand.reasons.append(
                "событие вне выбранного окна (архивный/последний superevent) "
                "(простыми словами: свежих сигналов за это время не было, поэтому показано последнее доступное старое событие)"
            )
        else:
            cand.novelty_score += 1
            cand.reasons.append(
                "свежий алерт в выбранном окне (+1) "
                "(простыми словами: сообщение появилось совсем недавно, мы смотрим его одним из первых)"
            )
        if sky.area90_deg2 is not None and sky.area90_deg2 < 250:
            cand.novelty_score += 1
            cand.reasons.append(
                f"хорошая локализация: 90% площадь {sky.area90_deg2:.1f} deg² (+1) "
                "(простыми словами: область на небе, где находится источник, довольно компактная — проще проверять)"
            )
        if xm.performed:
            if not xm.pulsar_hits and len(xm.interesting_hits) == 0:
                cand.novelty_score += 2
                cand.reasons.append(
                    "в SIMBAD вокруг пика skymap нет не-звёздных/пульсарных объектов (+2) "
                    "(простыми словами: в этом месте неба справочник не знает никаких известных пульсаров или галактик, так что объект может быть новым)"
                )
            else:
                cand.reasons.append(
                    f"в SIMBAD есть интересные объекты: {len(xm.interesting_hits)} "
                    f"(пульсаров: {len(xm.pulsar_hits)}) — проверить вручную "
                    "(простыми словами: в этом месте неба уже есть известные объекты, надо проверить, не они ли это)"
                )
        else:
            cand.reasons.append(
                f"кросс-матч не выполнен: {xm.note} "
                "(простыми словами: не удалось сверить с каталогом, потому что не нашли точные координаты)"
            )

        if in_gwtc:
            cand.novelty_score = min(cand.novelty_score, 1)

    if cand.disqualified:
        cand.hypothesis = "фоновое / отозванное / тестовое событие (простыми словами: не настоящий новый космический сигнал)"
        cand.confidence = "высокая (простыми словами: тут сомнений почти нет — есть явная метка помехи/отмены/теста)"
        cand.verdict = "🔴 Не реальный новый сигнал (простыми словами: это не новый объект, а помеха, отмена или тест)"
    elif in_gwtc:
        cand.hypothesis = f"известное событие GWTC: {mass.class_label} (простыми словами: это уже открытое ранее событие из каталога)"
        cand.confidence = "высокая (простыми словами: мы точно знаем, что оно уже есть в списке открытий)"
        cand.verdict = "🔴 Известное событие (GWTC) (простыми словами: уже открывали раньше, новым не является)"
    else:
        cand.hypothesis = f"GW-кандидат: {mass.class_label} (простыми словами: похоже на столкновение чёрных дыр или нейтронных звёзд, но это пока кандидат для проверки)"
        cand.confidence = "средняя (простыми словами: есть хорошие признаки, но нужна ручная перепроверка)" if cand.novelty_score >= 2 else "низкая (простыми словами: признаков пока мало, может оказаться шумом)"
        cand.alternatives = [
            "шум / инструментальный артефакт (простыми словами: просто случайная помеха в приборе)",
            "известное событие GWTC (простыми словами: его уже открывали и записали в каталог раньше)",
        ]
        cand.verdict = (
            "🟢 Скорее всего НОВЫЙ кандидат (простыми словами: в каталогах такого не нашли, но это ещё не открытие, а повод проверить)"
            if cand.novelty_score >= 4
            else "🟡 Требует проверки (простыми словами: может быть новым, а может быть шумом или старым событием — нужна ручная проверка)"
        )

    return cand


def explain_class(cand: Candidate) -> Optional[str]:
    key = (cand.mass.class_label or "").lower()
    for k, text in CLASS_EXPLAIN.items():
        if k in key:
            return text
    return None


# ============================================================================
# UI
# ============================================================================

def render_card(cand: Candidate) -> None:
    icon = "🔴" if (cand.disqualified or cand.in_gwtc) else ("🟢" if cand.novelty_score >= 4 else "🟡")
    fb = "  [архив вне окна] (простыми словами: это последнее доступное событие, а не свежее)" if cand.is_fallback else ""
    title = f"{icon} {cand.source_id} · score={cand.novelty_score} · {cand.verdict}{fb}"

    with st.expander(title, expanded=(cand.novelty_score >= 3 and not cand.disqualified)):
        c1, c2, c3 = st.columns(3)

        with c1:
            ts_str = (
                datetime.fromtimestamp(cand.timestamp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                if cand.timestamp else "—"
            )
            st.markdown(f"**Время:** {ts_str} (простыми словами: момент, когда детекторы зафиксировали сигнал, по всемирному времени)")
            st.markdown(f"**Гипотеза:** {cand.hypothesis}")
            st.markdown(f"**Уверенность:** {cand.confidence}")
            if cand.labels:
                st.markdown(
                    f"**Метки:** `{', '.join(cand.labels)}` "
                    "(простыми словами: BBH — две чёрные дыры; BNS — две нейтронные звезды; CBC — столкновение компактных объектов вроде них)"
                )
            st.markdown(f"**Вердикт:** {cand.verdict}")
            if cand.grace_url:
                st.markdown(f"[Открыть событие в GraceDB]({cand.grace_url}) (простыми словами: официальная страница этого алерта у детекторов)")

        with c2:
            sk = cand.skymap
            if sk.ra is not None:
                st.markdown(f"**RA / Dec:** {sk.ra:.4f} / {sk.dec:.4f} (простыми словами: координаты на небе — как адрес, где искать источник)")
                st.caption(f"источник: {sk.source} (простыми словами: откуда взяли координаты — из карты вероятности skymap)")
            else:
                st.warning(f"Координаты: {sk.source} (простыми словами: точное место на небе пока не известно)")
            if sk.area90_deg2 is not None:
                st.markdown(f"**90% площадь:** {sk.area90_deg2:,.2f} deg² (простыми словами: пятно на небе, внутри которого с шансом 90% находится источник; чем меньше, тем точнее)")
            if sk.area50_deg2 is not None:
                st.markdown(f"**50% площадь:** {sk.area50_deg2:,.2f} deg² (простыми словами: самое вероятное ядро этого пятна — с шансом 50%)")
            if sk.distance_mpc is not None:
                st.markdown(f"**Расстояние:** {sk.distance_mpc:,.0f} Мпк (простыми словами: примерно сколько до события; 1 Мпк ≈ 3.26 миллиона световых лет)")

        with c3:
            m = cand.mass
            if m.mass_msun is not None:
                st.markdown(f"**Масса:** {m.mass_msun:.2f} M☉ (простыми словами: сколько это в массах нашего Солнца; 1 M☉ ≈ 2×10³⁰ кг)")
                if m.m1_msun and m.m2_msun:
                    st.caption(f"m1 ≈ {m.m1_msun:.2f} M☉, m2 ≈ {m.m2_msun:.2f} M☉ (простыми словами: сколько весили два объекта до столкновения)")
                if m.chirp_msun:
                    st.caption(f"chirp mass ≈ {m.chirp_msun:.2f} M☉ (простыми словами: усреднённая масса пары, по которой сигнал «звучит» на определённой высоте)")
                if m.rg_km is not None:
                    st.markdown(
                        f"**r_g:** {m.rg_km:,.2f} км "
                        f"({m.rg_au:.7f} а.е., {m.rg_rsun:.5f} R☉) "
                        "(простыми словами: гравитационный радиус — размер границы чёрной дыры, откуда даже свет не может вырваться)"
                    )
                if m.physical_radius_km:
                    st.caption(f"физический радиус НЗ ≈ {m.physical_radius_km:.1f} км (простыми словами: реальный размер нейтронной звезды — как небольшой город поперёк)")
                if m.method:
                    st.caption(f"метод: {m.method} (простыми словами: откуда взяли массу — из полей GraceDB или оценки)")
                if m.note:
                    st.caption(m.note)
            else:
                st.markdown(f"**Класс:** {m.class_label} (простыми словами: тип объекта, определённый по метке или массе)")
                if m.note:
                    st.caption(m.note)

        expl = explain_class(cand)
        if expl:
            st.info(f"**Что это:** {expl}")

        st.markdown("**Причины скоринга:** (простыми словами: почему программа поставила столько баллов новизны)")
        for r in cand.reasons:
            st.markdown(f"- {r}")

        if cand.alternatives:
            st.markdown(f"**Альтернативы:** {'; '.join(cand.alternatives)} (простыми словами: на что ещё это может быть похоже)")

        st.markdown("**Кросс-матч (SIMBAD):** (простыми словами: проверка по огромному справочнику известных звёзд, галактик и пульсаров — не нашли ли мы уже известное)")
        xm = cand.crossmatch
        if xm.performed:
            st.success(f"✅ Выполнен: {xm.note} (простыми словами: сверка реально прошла, и мы получили ответ из справочника)")
            if xm.nearest_name:
                st.caption(f"Ближайший объект: {xm.nearest_name} ({xm.nearest_sep_arcsec:.1f}\") (простыми словами: ближайшая известная штука в этом месте неба и расстояние до неё)")
            if xm.pulsar_hits:
                st.warning(f"Пульсары в поле: {[h['main_id'] for h in xm.pulsar_hits[:5]]} (простыми словами: в этом районе неба есть известные пульсары — возможно, сигнал от них)")
            if xm.interesting_hits:
                with st.expander(f"Не-звёздные объекты ({len(xm.interesting_hits)}) (простыми словами: известные галактики, пульсары или другие необычные штуки в поле)"):
                    for h in xm.interesting_hits[:15]:
                        st.markdown(f"- `{h['main_id']}` · otype=`{h['otype']}` · sep={h['sep_arcsec']}")
        else:
            st.error(f"❌ Не выполнен: {xm.note} (простыми словами: сверку сделать не получилось, потому что не было координат)")

        # --- РЕАЛЬНЫЙ ЭТАЛОННЫЙ ЗВУК ПОХОЖЕГО ОБЪЕКТА ---
        if cand.channel == "gracedb_gw" and not cand.disqualified:
            ref = get_reference_audio_for_candidate(cand)
            st.markdown(
                "**🔊 Звук (sonification) похожего подтверждённого объекта:** "
                "(простыми словами: переводим колебания гравитационных волн в звук, который слышит ухо; это не настоящий звук в вакууме, а способ «услышать» данные)"
            )
            if ref.available and ref.wav_bytes:
                st.audio(ref.wav_bytes, format="audio/wav")
                st.warning(ref.warning)
                st.caption(f"Эталон: {ref.ref_name} — {ref.ref_class}. Источник: {ref.source}.")
                st.caption(
                    "Это реальные strain-данные GWOSC, полоса 35–350 Гц, 8 секунд вокруг момента слияния, "
                    "переведённые в слышимый WAV. Не звук кандидата. "
                    "(простыми словами: мы взяли настоящую запись от похожего уже доказанного столкновения и проигрываем её как ориентир)"
                )
                if ref.debug:
                    st.caption(f"diag: {ref.debug}")
            else:
                st.info(ref.warning)
                if ref.debug:
                    st.caption(f"diag: {ref.debug}")

        if cand.debug_files:
            with st.expander(f"Диагностика: файлы события ({len(cand.debug_files)}) (простыми словами: какие файлы реально прислал GraceDB, чтобы видеть, откуда взялись skymap и данные)"):
                for fn in cand.debug_files:
                    st.code(fn, language=None)
                if cand.skymap.skymap_url:
                    st.caption(f"выбранный skymap: {cand.skymap.skymap_url}")

        st.markdown("**Чек-лист:** (простыми словами: что человеку нужно проверить руками, прежде чем считать это открытием)")
        key_base = f"chk_{cand.source_id}_{cand.is_fallback}"
        for i, item in enumerate(cand.checklist):
            st.checkbox(item, key=f"{key_base}_{i}")

        with st.form(f"alert_{cand.source_id}_{abs(hash(title))}"):
            st.text_area(
                "Черновик заявки (GCN / ATel): (простыми словами: заранее заполненный текст сообщения для учёных, но отправляет его только человек после проверки)",
                value=(
                    f"Subject: Candidate {cand.source_id}\n\n"
                    f"Channel: {cand.channel}\n"
                    f"Verdict: {cand.verdict}\n"
                    f"Hypothesis: {cand.hypothesis}\n"
                    f"Crossmatch: {xm.note}\n"
                    f"(Проверить вручную перед отправкой)"
                ),
                height=140,
            )
            st.form_submit_button("📋 Скопировать")


def main() -> None:
    st.title("🔭 Signal Hunter v1.7 (простыми словами: ловушка для свежих космических сигналов — ищем то, чего ещё нет в каталогах)")
    st.caption(
        "GraceDB → skymap FITS → SIMBAD → GWTC (простыми словами: берём свежие алерты детекторов, находим примерное место на небе, сверяем со справочниками и отсекаем уже известное). "
        "Звук — эталон подтверждённого похожего объекта из GWOSC, с явной подписью (простыми словами: включаем реальный звук похожего уже открытого объекта, чтобы было с чем сравнить, и честно пишем, что это не запись самого кандидата)."
    )

    if not SKYMAP_OK:
        st.error("healpy / astropy не установлены — skymap не будет читаться (простыми словами: без этих библиотек программа не сможет понять карту неба).")
    if not AUDIO_LIBS_OK:
        st.warning("scipy / h5py / numpy не установлены — эталонный звук будет недоступен (простыми словами: без них не получится превратить научные данные в аудио).")

    with st.sidebar:
        st.header("⚙️ Настройки (простыми словами: что и за какой период искать)")
        hours = st.slider("Окно, часов (простыми словами: за сколько последних часов смотреть алерты)", 1, 720, 72)
        limit = st.slider("Макс. событий GraceDB (простыми словами: сколько последних событий максимум показать)", 5, 50, 10)
        allow_fallback = st.checkbox("Если пусто — показать последние в GraceDB (простыми словами: если свежих нет, взять самое последнее старое)", value=True)
        only_new = st.checkbox("Показывать только новых кандидатов (скрыть DQ и GWTC) (простыми словами: спрятать всё, что точно помеха или уже известно)", value=False)
        if st.button("🔄 Обновить GraceDB и звук (простыми словами: заново запросить данные и пересобрать звук)", type="primary"):
            st.cache_data.clear()

        st.divider()
        st.caption("⚠️ Кандидаты ≠ подтверждённые открытия (простыми словами: программа показывает только подозрения, а не готовые научные открытия).")
        st.caption("Звук под объектом — эталон похожего подтверждённого объекта, не звук кандидата (простыми словами: это запись похожего уже доказанного события для сравнения).")

    since = (datetime.now(timezone.utc) - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%S")

    with st.spinner("Опрашиваю GraceDB, качаю skymap, ищу пик и делаю кросс-матч... (простыми словами: собираю свежие сообщения, читаю карту неба и проверяю справочники)"):
        events = gracedb_poll(since, limit=limit, allow_fallback=allow_fallback)

    if not events:
        st.warning("GraceDB не вернул событий. Нажми «Обновить» или увеличь окно (простыми словами: за это время сообщений нет — можно посмотреть более широкий период).")
        return

    fb_count = sum(1 for e in events if e.get("_fallback"))
    if fb_count == len(events):
        st.warning(f"За последние {hours} ч событий нет — показаны последние доступные superevents (простыми словами: свежих нет, поэтому показаны самые последние старые).")
    else:
        st.success(f"Найдено {len(events)} superevents за {hours} ч (простыми словами: найдено столько свежих сообщений от детекторов)")

    candidates: list[Candidate] = []
    for ev in events:
        try:
            links = ev.get("links") or {}
            pref_id = ev.get("preferred_event")
            ev_url = links.get("event")
            if not ev_url and pref_id:
                ev_url = f"{GRACEDB_BASE}/api/events/{pref_id}/"
            se_url = links.get("self") or f"{GRACEDB_BASE}/api/superevents/{ev.get('superevent_id')}/"

            event_data = get_json(ev_url) if ev_url else {}
            if not event_data and pref_id:
                event_data = get_json(f"{GRACEDB_BASE}/api/events/{pref_id}/")

            files = list_event_files(ev_url, se_url)
            cand = build_gw_candidate(ev, event_data, files)
            candidates.append(cand)
        except Exception as exc:
            st.error(f"Ошибка обработки {ev.get('superevent_id')}: {exc} (простыми словами: не удалось разобрать одно из событий)")

    filtered = []
    for c in candidates:
        if only_new and (c.disqualified or c.in_gwtc):
            continue
        filtered.append(c)

    filtered.sort(key=lambda c: (c.novelty_score, c.timestamp), reverse=True)

    if not filtered:
        st.info("Нет кандидатов после фильтра (простыми словами: после отсева ничего не осталось — либо всё старое/помехи, либо не подошло под фильтр).")
        return

    for c in filtered:
        render_card(c)


if __name__ == "__main__":
    main()
