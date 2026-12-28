"""
Signal Hunter v0.6 — Streamlit app.
Ловит GW-алерты GraceDB, извлекает координаты из skymap (или event/extra),
выполняет реальный кросс-матч по SIMBAD, считает массу в M☉ и r_g,
выдаёт карточку кандидата и чек-лист.
"""

from __future__ import annotations

import io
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
    SKYMAP_AVAILABLE = True
except Exception:
    SKYMAP_AVAILABLE = False
    np = None
    fits = None
    hp = None

# ============================================================================
# КОНСТАНТЫ
# ============================================================================

GM_SUN_OVER_C2_KM = 1.476625
SCHWARZSCHILD_KM_PER_MSUN = 2.0 * GM_SUN_OVER_C2_KM  # ≈ 2.953 км на M☉
AU_KM = 149_597_870.7

GRACEDB_URL = "https://gracedb.ligo.org/api/superevents/"
GRACEDB_BASE = "https://gracedb.ligo.org"
SIMBAD_TAP = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"

st.set_page_config(page_title="Signal Hunter", page_icon="🔭", layout="wide")


# ============================================================================
# МОДЕЛИ
# ============================================================================

@dataclass
class Signal:
    channel: str
    timestamp: float
    ra: Optional[float] = None
    dec: Optional[float] = None
    error_deg: Optional[float] = None
    parameters: dict[str, Any] = field(default_factory=dict)
    source_id: Optional[str] = None
    is_fallback: bool = False
    coords_source: str = ""


@dataclass
class Candidate:
    signal: Signal
    crossmatch_performed: bool = False
    crossmatch_radius_arcsec: float = 0.0
    catalog_hit: bool = False
    catalog_name: Optional[str] = None
    catalog_details: str = ""
    novelty_score: int = 0
    reasons: list[str] = field(default_factory=list)
    hypothesis: str = "не классифицируется"
    confidence: str = "unclassified"
    alternatives: list[str] = field(default_factory=list)
    checklist: list[str] = field(default_factory=list)
    mass_msun: Optional[float] = None
    mass_components: str = ""
    rg_km: Optional[float] = None
    rg_au: Optional[float] = None
    mass_note: str = ""
    disqualified: bool = False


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


def parse_iso_ts(s: Any) -> float:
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
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, dict):
        for k in ("best", "value", "median", "mean"):
            if k in x:
                return to_float(x[k])
        return None
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(x))
    return float(m.group()) if m else None


# ============================================================================
# ФИЗИКА: МАССА И РАЗМЕР (в M☉)
# ============================================================================

def rg_km(mass_msun: float) -> float:
    return SCHWARZSCHILD_KM_PER_MSUN * mass_msun


def rg_au(mass_msun: float) -> float:
    return rg_km(mass_msun) / AU_KM


def masses_from_chirp(chirp: float, q: float) -> tuple[float, float]:
    eta = q / (1.0 + q) ** 2
    m_tot = chirp / (eta ** 0.6)
    m1 = m_tot / (1.0 + q)
    m2 = q * m1
    return m1, m2


def mass_from_gw(params: dict) -> tuple[Optional[float], str, str]:
    m1 = to_float(params.get("mass_1_source") or params.get("mass_1"))
    m2 = to_float(params.get("mass_2_source") or params.get("mass_2"))
    chirp = to_float(params.get("chirp_mass") or params.get("chirp_mass_source"))
    q = to_float(params.get("q"))
    z = to_float(params.get("redshift")) or 0.0

    if m1 is not None and m2 is not None:
        return (
            m1 + m2,
            "источник-фрейм (GraceDB)",
            f"m1 ≈ {m1:.1f} M☉, m2 ≈ {m2:.1f} M☉",
        )

    if chirp is None:
        return None, "", ""

    if q is not None and q > 0:
        m1f, m2f = masses_from_chirp(chirp, q)
        m_tot = (m1f + m2f) / (1 + z) if z else (m1f + m2f)
        return (
            m_tot,
            f"chirp mass + q={q:.2f}",
            f"m1 ≈ {m1f / (1 + z) if z else m1f:.1f} M☉, "
            f"m2 ≈ {m2f / (1 + z) if z else m2f:.1f} M☉",
        )

    m_tot = chirp / (1 + z) if z else chirp
    return m_tot, "chirp mass (без q)", "индивидуальные массы не оценены"


# ============================================================================
# SIMBAD CROSSMATCH (реальный)
# ============================================================================

@st.cache_data(ttl=3600, show_spinner=False)
def simbad_cone(ra: float, dec: float, radius_arcsec: float) -> list[dict]:
    radius_deg = radius_arcsec / 3600.0
    query = (
        "SELECT TOP 50 main_id, ra, dec, otype FROM basic "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra}, {dec}, {radius_deg})) = 1"
    )
    try:
        r = requests.get(
            SIMBAD_TAP,
            params={"REQUEST": "doQuery", "LANG": "ADQL",
                    "FORMAT": "json", "QUERY": query},
            timeout=25,
        )
        r.raise_for_status()
        data = r.json()
        cols = [c["name"] for c in data.get("metadata", [])]
        return [dict(zip(cols, row)) for row in data.get("data", [])]
    except Exception:
        return []


# ============================================================================
# GRACEDB: POLL, DETAILS, SKYMAP PEAK
# ============================================================================

@st.cache_data(ttl=60, show_spinner=False)
def gracedb_poll(since_iso: str, limit: int = 20, allow_fallback: bool = True) -> list[dict]:
    try:
        r = requests.get(GRACEDB_URL, params={"format": "json", "count": 200}, timeout=25)
        r.raise_for_status()
        events = r.json().get("superevents", [])
    except Exception as exc:
        st.error(f"GraceDB ошибка: {exc}")
        return []

    for ev in events:
        ev["_ts"] = parse_iso_ts(ev.get("created"))
        ev["_fallback"] = False

    events_sorted = sorted(events, key=lambda e: e["_ts"], reverse=True)
    since_ts = parse_iso_ts(since_iso)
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
def fetch_event_details(event_url: Optional[str]) -> dict:
    event_url = absolute_url(event_url)
    if not event_url:
        return {}
    try:
        r = requests.get(event_url, params={"format": "json"}, timeout=15)
        if r.ok:
            return r.json()
    except Exception:
        pass
    return {}


def find_skymap_url(ev_details: dict, ev_summary: dict) -> Optional[str]:
    # 1) прямые ссылки
    for obj in (ev_details, ev_summary):
        links = obj.get("links") or {}
        for key in ("skymap_fits", "skymap", "moc"):
            u = links.get(key)
            if u and any(x in u.lower() for x in (".fits", "bayestar", "cwb", "lib")):
                return absolute_url(u)

    # 2) листинг файлов
    for obj in (ev_details, ev_summary):
        links = obj.get("links") or {}
        files_url = links.get("files")
        if files_url:
            files_url = absolute_url(files_url)
            try:
                r = requests.get(files_url, params={"format": "json"}, timeout=15)
                if r.ok:
                    data = r.json()
                    items = data.get("files") if isinstance(data, dict) else data
                    if isinstance(items, dict):
                        items = list(items.values())
                    candidates: list[tuple[str, str]] = []
                    if isinstance(items, list):
                        for it in items:
                            if isinstance(it, dict):
                                name = it.get("name") or it.get("fileName") or ""
                                url = it.get("link") or it.get("url") or ""
                            else:
                                name = str(it)
                                url = ""
                            if name.endswith((".fits", ".fits.gz")):
                                full = absolute_url(url or (files_url.rstrip("/") + "/" + name))
                                candidates.append((name, full))
                    for pref in ("bayestar.fits.gz", "cwb.fits.gz", "lib.fits.gz", "skymap.fits.gz"):
                        for name, full in candidates:
                            if name.endswith(pref):
                                return full
                    for name, full in candidates:
                        if "multiorder" not in name.lower():
                            return full
                    if candidates:
                        return candidates[0][1]
            except Exception:
                pass

    # 3) пробуем стандартные имена
    base = None
    for obj in (ev_details, ev_summary):
        links = obj.get("links") or {}
        if links.get("files"):
            base = absolute_url(links["files"]).rstrip("/")
            break
        if links.get("self"):
            base = absolute_url(links["self"]).rstrip("/") + "/files"
            break
    if base:
        for fname in ("bayestar.fits.gz", "cwb.fits.gz", "lib.fits.gz"):
            url = f"{base}/{fname}"
            try:
                h = requests.head(url, timeout=8, allow_redirects=True)
                if h.ok:
                    return url
            except Exception:
                pass
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def skymap_peak_coords(skymap_url: str) -> tuple[Optional[float], Optional[float], str]:
    if not SKYMAP_AVAILABLE:
        return None, None, "нет healpy/astropy для чтения skymap"
    try:
        r = requests.get(skymap_url, timeout=60)
        r.raise_for_status()
        with fits.open(io.BytesIO(r.content)) as hdul:
            for hdu in hdul:
                hdr = hdu.header
                data = hdu.data
                if data is None:
                    continue
                names = getattr(data, "names", None)
                if "NSIDE" in hdr and names and "PROB" in names:
                    nside = int(hdr["NSIDE"])
                    ordering = str(hdr.get("ORDERING", "RING")).upper()
                    nest = ordering.startswith("NEST")
                    prob = np.asarray(data["PROB"], dtype=float)
                    idx = int(np.argmax(prob))
                    theta, phi = hp.pix2ang(nside, idx, nest=nest)
                    ra = float(np.degrees(phi))
                    dec = float(90.0 - np.degrees(theta))
                    return ra, dec, f"skymap peak (nside={nside}, {ordering})"
        return None, None, "skymap прочитана, но пик не найден"
    except Exception as exc:
        return None, None, f"ошибка skymap: {exc}"


def pick_key(d: dict, keys: tuple[str, ...]) -> Any:
    if not isinstance(d, dict):
        return None
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    # регистронезависимый поиск
    lower = {str(k).lower(): v for k, v in d.items()}
    for k in keys:
        if k.lower() in lower and lower[k.lower()] is not None:
            return lower[k.lower()]
    return None


def extract_coords(ev_summary: dict, details: dict) -> tuple[Optional[float], Optional[float], str]:
    extra = details.get("extra") or {}
    params_block = details.get("parameters") or {}
    sources = [details, extra, params_block, ev_summary]

    for src in sources:
        ra = to_float(pick_key(src, ("ra", "RA", "ra_deg", "right_ascension")))
        dec = to_float(pick_key(src, ("dec", "DEC", "dec_deg", "declination")))
        if ra is not None and dec is not None:
            return ra, dec, "event/extra поля"

    skymap_url = find_skymap_url(details, ev_summary)
    if skymap_url:
        ra, dec, note = skymap_peak_coords(skymap_url)
        if ra is not None and dec is not None:
            return ra, dec, note
        return None, None, note

    return None, None, "координаты отсутствуют (нет ra/dec и skymap)"


# ============================================================================
# КЛАССИФИКАЦИЯ И СКОРИНГ
# ============================================================================

CHECKLIST = {
    "gracedb": [
        "Проверить FAR и p_astro в GraceDB",
        "Проверить skymap (90% область) и объекты SIMBAD в поле",
        "Проверить известный транзиент/пульсар в error ellipse",
        "Сверить с GWTC — не опубликовано ли уже",
    ],
    "chime_voevent": [
        "Пересчитать DM по поддиапазонам",
        "Проверить RFI и известные передатчики",
        "Проверить известный пульсар в луче (ATNF)",
        "Проверить повторяемость (FRBCAT)",
    ],
    "tart_raw": [
        "Проверить заголовок пакета и метки времени",
        "Проверить saturation / clipping",
        "Сверить с каталогом ярких радиоисточников",
        "Multi-antenna coincidence",
    ],
}


def classify_and_score(
    sig: Signal,
    crossmatch_performed: bool,
    has_catalog_hit: bool,
) -> Candidate:
    cand = Candidate(signal=sig)
    cand.crossmatch_performed = crossmatch_performed
    cand.catalog_hit = has_catalog_hit
    p = sig.parameters

    if not crossmatch_performed:
        cand.reasons.append("кросс-матч не выполнен (нет координат/skymap)")
    elif not has_catalog_hit:
        cand.novelty_score += 2
        cand.reasons.append("нет совпадений в SIMBAD (+2)")
    else:
        cand.reasons.append("есть совпадения в SIMBAD — проверить вручную")

    far = to_float(p.get("far"))
    if far is not None and far < 1e-7:
        cand.novelty_score += 1
        cand.reasons.append(f"низкий FAR={far:.2e} (+1)")

    p_astro = to_float(p.get("p_astro"))
    if p_astro is not None and p_astro > 0.9:
        cand.novelty_score += 1
        cand.reasons.append(f"высокий p_astro={p_astro:.2f} (+1)")

    labels = [str(x).upper() for x in (p.get("labels") or [])]
    if any("TERRESTRIAL" in l for l in labels):
        cand.disqualified = True
        cand.reasons.append("метка Terrestrial — не астрофизический сигнал")

    if sig.channel == "gracedb":
        why: list[str] = []
        if far is not None and far < 1e-8:
            why.append(f"FAR={far:.1e}")
        if p_astro is not None and p_astro > 0.9:
            why.append(f"p_astro={p_astro:.2f}")
        for lab in ("BBH", "BNS", "NSBH"):
            if any(lab in l for l in labels):
                why.append(f"метка {lab}")
        if why:
            cand.hypothesis = "кандидат в GW-слияние"
            cand.confidence = "средняя"
            cand.reasons.extend([f"признак: {w}" for w in why])
        else:
            cand.hypothesis = "GW-алерт без сильных признаков"
            cand.confidence = "низкая"

        cand.alternatives = [
            "шум / инструментальный артефакт",
            "известное событие (проверить GWTC)",
        ]

        m, note, comps = mass_from_gw(p)
        if m:
            cand.mass_msun = m
            cand.rg_km = rg_km(m)
            cand.rg_au = rg_au(m)
            cand.mass_note = note
            cand.mass_components = comps

    cand.checklist = CHECKLIST.get(sig.channel, ["Требуется ручная проверка"])
    return cand


# ============================================================================
# ОБРАБОТКА SUPEREVENT
# ============================================================================

def process_superevent(ev: dict) -> Candidate:
    ts = ev.get("_ts") or parse_iso_ts(ev.get("created"))

    links = ev.get("links") or {}
    ev_url = (
        links.get("preferred_event")
        or links.get("event")
        or ev.get("preferred_event")
    )
    details = fetch_event_details(ev_url)

    extra = details.get("extra") or {}
    params_block = details.get("parameters") or {}

    def pick(key: str):
        for src in (details, extra, params_block, ev):
            if isinstance(src, dict) and src.get(key) is not None:
                return src[key]
        return None

    params = {
        "superevent_id": ev.get("superevent_id"),
        "far": ev.get("far") if ev.get("far") is not None else pick("far"),
        "p_astro": ev.get("p_astro") if ev.get("p_astro") is not None else pick("p_astro"),
        "labels": list(ev.get("labels", [])),
        "preferred_event": ev.get("preferred_event"),
        "chirp_mass": pick("chirp_mass") or pick("chirp_mass_source"),
        "mass_1_source": pick("mass_1_source"),
        "mass_2_source": pick("mass_2_source"),
        "mass_1": pick("mass_1"),
        "mass_2": pick("mass_2"),
        "redshift": pick("redshift"),
        "q": pick("q"),
    }

    ra, dec, coords_source = extract_coords(ev, details)
    err_deg = to_float(pick("error_deg"))

    sig = Signal(
        channel="gracedb",
        timestamp=ts,
        ra=ra,
        dec=dec,
        error_deg=err_deg,
        parameters=params,
        source_id=ev.get("superevent_id"),
        is_fallback=bool(ev.get("_fallback")),
        coords_source=coords_source,
    )

    crossmatch_performed = False
    hits: list[dict] = []
    radius_arcsec = 0.0
    cat_hit = False
    cat_name = None
    cat_details = ""

    if sig.ra is not None and sig.dec is not None:
        if coords_source.startswith("skymap"):
            radius_arcsec = 3600.0  # 1° вокруг пика skymap
        else:
            radius_arcsec = max(60.0, (err_deg or 0.01) * 3600.0)
        hits = simbad_cone(sig.ra, sig.dec, radius_arcsec)
        crossmatch_performed = True
        cat_hit = len(hits) > 0
        cat_name = hits[0].get("main_id") if hits else None
        interesting = [
            h for h in hits
            if str(h.get("otype", "")).strip() not in ("*", "V*", "**", "Star")
        ]
        cat_details = (
            f"выполнен: SIMBAD, {len(hits)} объектов в радиусе {radius_arcsec:.0f}\" "
            f"(не-звёзд: {len(interesting)})"
        )
    else:
        cat_details = f"не выполнен: {coords_source}"

    cand = classify_and_score(sig, crossmatch_performed, cat_hit)
    cand.catalog_name = cat_name
    cand.catalog_details = cat_details
    cand.crossmatch_radius_arcsec = radius_arcsec
    return cand


# ============================================================================
# ДЕМО-СИГНАЛ (тоже делает реальный SIMBAD)
# ============================================================================

def demo_candidate() -> Candidate:
    demo_ra, demo_dec = 123.45, -21.3
    radius = 1800.0
    hits = simbad_cone(demo_ra, demo_dec, radius)
    sig = Signal(
        channel="gracedb",
        timestamp=datetime.now(timezone.utc).timestamp(),
        ra=demo_ra,
        dec=demo_dec,
        error_deg=0.5,
        parameters={
            "superevent_id": "S DEMO",
            "far": 1e-9,
            "p_astro": 0.95,
            "labels": ["BBH"],
            "chirp_mass": 30.2,
            "q": 0.79,
            "redshift": 0.09,
        },
        source_id="S DEMO",
        coords_source="демо-координаты",
    )
    cand = classify_and_score(sig, True, len(hits) > 0)
    cand.catalog_name = hits[0].get("main_id") if hits else None
    cand.crossmatch_radius_arcsec = radius
    cand.catalog_details = (
        f"выполнен: SIMBAD, {len(hits)} объектов в радиусе {radius:.0f}\""
    )
    return cand


# ============================================================================
# UI
# ============================================================================

def render_card(cand: Candidate) -> None:
    sig = cand.signal
    if cand.disqualified:
        border = "🔴"
    elif cand.novelty_score >= 3:
        border = "🟢"
    else:
        border = "🟡"

    fallback_tag = "  [архив вне окна]" if sig.is_fallback else ""
    title = f"{border} {sig.source_id or 'без id'}  ·  score={cand.novelty_score}{fallback_tag}"

    with st.expander(title, expanded=cand.novelty_score >= 3):
        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown(f"**Канал:** `{sig.channel}`")
            ts_str = (
                datetime.fromtimestamp(sig.timestamp, tz=timezone.utc)
                .strftime("%Y-%m-%d %H:%M:%S UTC")
                if sig.timestamp else "—"
            )
            st.markdown(f"**Время:** {ts_str}")
            st.markdown(f"**Гипотеза:** {cand.hypothesis}")
            st.markdown(f"**Уверенность:** {cand.confidence}")
            if cand.alternatives:
                st.markdown(f"**Альтернативы:** {'; '.join(cand.alternatives)}")
            if cand.disqualified:
                st.error("⛔ Дисквалифицирован")

        with col2:
            if sig.ra is not None and sig.dec is not None:
                st.markdown(f"**RA / Dec:** {sig.ra:.4f} / {sig.dec:.4f}")
                st.caption(f"источник координат: {sig.coords_source}")
            if cand.mass_msun is not None:
                st.markdown(f"**Масса:** {cand.mass_msun:.2f} M☉")
                if cand.mass_components:
                    st.caption(cand.mass_components)
                st.markdown(
                    f"**Гравитационный радиус:** {cand.rg_km:,.1f} км  "
                    f"({cand.rg_au:.4f} а.е.)"
                )
                if cand.mass_note:
                    st.caption(f"метод: {cand.mass_note}")
            else:
                st.markdown("**Масса:** нет в данных GraceDB")

        st.markdown("**Причины скоринга:**")
        for r in cand.reasons:
            st.markdown(f"- {r}")

        st.markdown("**Кросс-матч:**")
        if cand.crossmatch_performed:
            st.success(
                f"✅ Выполнен: SIMBAD, радиус {cand.crossmatch_radius_arcsec:.0f}\""
            )
            st.caption(cand.catalog_details)
            if cand.catalog_hit:
                st.info(f"Первый объект: {cand.catalog_name}")
            else:
                st.info("В радиусе поиска объектов SIMBAD нет.")
        else:
            st.error(f"❌ Не выполнен: {cand.catalog_details}")

        st.markdown("**Чек-лист:**")
        key_base = f"chk_{sig.source_id}_{abs(hash(cand.hypothesis))}"
        for i, item in enumerate(cand.checklist):
            st.checkbox(item, key=f"{key_base}_{i}")

        mass_line = f"Mass: {cand.mass_msun:.2f} M☉\n" if cand.mass_msun else "Mass: n/a\n"
        rg_line = f"r_g: {cand.rg_km:,.1f} km\n" if cand.rg_km else ""
        cross_line = (
            f"Crossmatch: SIMBAD, {cand.catalog_details}\n"
            if cand.crossmatch_performed else
            f"Crossmatch: NOT PERFORMED ({cand.catalog_details})\n"
        )
        draft = (
            f"Subject: Candidate {sig.source_id}\n\n"
            f"Channel: {sig.channel}\n"
            f"Hypothesis: {cand.hypothesis}\n"
            f"{mass_line}{rg_line}{cross_line}"
            f"Checklist: {len(cand.checklist)} items\n"
            "(Черновик — проверить вручную перед отправкой)"
        )
        with st.form(f"alert_form_{sig.source_id}"):
            st.text_area("Черновик заявки (GCN/ATel):", value=draft, height=140)
            st.form_submit_button("📋 Скопировать (человек отправляет)")


def main() -> None:
    st.title("🔭 Signal Hunter")
    st.caption(
        "Ловит сигналы, извлекает координаты из skymap, выполняет кросс-матч по SIMBAD, "
        "считает массу в M☉ и гравитационный радиус."
    )

    if not SKYMAP_AVAILABLE:
        st.warning(
            "healpy/astropy не установлены — кросс-матч по skymap работать не будет. "
            "Обнови requirements.txt и перезапусти приложение."
        )

    with st.sidebar:
        st.header("⚙️ Настройки")
        channel = st.selectbox("Канал", ["gracedb", "chime_voevent", "tart_raw"])
        if channel != "gracedb":
            st.info("Этот адаптер в разработке. Пока работает GraceDB.")

        hours = st.slider("За сколько часов смотреть", 1, 720, 72)
        limit = st.slider("Максимум событий", 5, 100, 10)
        min_score = st.slider("Мин. novelty score", 0, 5, 0)
        allow_fallback = st.checkbox(
            "Если в окне пусто — показать последние в GraceDB", value=True
        )
        show_dq = st.checkbox("Показать дисквалифицированные", value=False)
        demo_mode = st.checkbox("Показать демо-кандидата (с реальным SIMBAD)", value=False)

        if st.button("🔄 Опросить GraceDB", type="primary"):
            st.cache_data.clear()

        st.divider()
        st.caption("v0.6 · Streamlit Community Cloud")
        st.caption("⚠️ Выдаёт кандидатов, не подтверждённые открытия.")

    since_dt = datetime.now(timezone.utc) - timedelta(hours=hours)
    since = since_dt.strftime("%Y-%m-%dT%H:%M:%S")

    candidates: list[Candidate] = []

    if demo_mode:
        candidates.append(demo_candidate())

    with st.spinner("Опрашиваю GraceDB и читаю skymap..."):
        events = gracedb_poll(since, limit=limit, allow_fallback=allow_fallback)

    if not events and not demo_mode:
        st.warning(
            "GraceDB не вернул событий. Нажми «Опросить GraceDB» или включи "
            "«Показать демо-кандидата»."
        )
    elif events:
        fallback_count = sum(1 for e in events if e.get("_fallback"))
        if fallback_count == len(events):
            st.warning(
                f"За последние {hours} ч событий нет — показаны последние доступные "
                f"в GraceDB (вне окна)."
            )
        else:
            st.success(f"Найдено {len(events)} superevents (окно {hours} ч)")

    for ev in events:
        try:
            cand = process_superevent(ev)
            candidates.append(cand)
        except Exception as exc:
            st.error(f"Ошибка обработки {ev.get('superevent_id')}: {exc}")

    filtered = [
        c for c in candidates
        if c.novelty_score >= min_score and (show_dq or not c.disqualified)
    ]

    if not filtered:
        st.info("Ни один кандидат не прошёл фильтр.")
        return

    filtered.sort(key=lambda c: (c.novelty_score, c.signal.timestamp), reverse=True)

    tab1, tab2 = st.tabs(["🟢 Кандидаты", "📊 Сводка"])

    with tab1:
        for c in filtered:
            render_card(c)

    with tab2:
        st.subheader("Распределение по score")
        score_counts: dict[int, int] = {}
        for c in filtered:
            score_counts[c.novelty_score] = score_counts.get(c.novelty_score, 0) + 1
        if score_counts:
            st.bar_chart(score_counts)

        st.subheader("Сводная таблица")
        rows = []
        for c in filtered:
            rows.append({
                "id": c.signal.source_id,
                "score": c.novelty_score,
                "кросс-матч": "✅" if c.crossmatch_performed else "❌",
                "SIMBAD объектов": c.catalog_details.split(":")[-1].strip() if c.crossmatch_performed else "—",
                "гипотеза": c.hypothesis,
                "масса M☉": f"{c.mass_msun:.2f}" if c.mass_msun else "—",
                "r_g, км": f"{c.rg_km:,.0f}" if c.rg_km else "—",
                "DQ": "⛔" if c.disqualified else "✅",
            })
        st.dataframe(rows, use_container_width=True)

    st.divider()
    st.caption(
        "Черновик заявки — только для копирования. Отправку делает человек. "
        "Не является научным открытием до независимой проверки."
    )


if __name__ == "__main__":
    main()
