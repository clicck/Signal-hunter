"""
Signal Hunter — Streamlit app (исправленная версия).
Ловит GW-алерты GraceDB, сверяет с SIMBAD, считает массу в M☉ и r_g, выдаёт карточку.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Any, Optional

import requests
import streamlit as st

# ============================================================================
# КОНСТАНТЫ
# ============================================================================

GM_SUN_OVER_C2_KM = 1.476625
SCHWARZSCHILD_KM_PER_MSUN = 2.0 * GM_SUN_OVER_C2_KM  # ≈ 2.953 км на M☉
AU_KM = 149_597_870.7

GRACEDB_URL = "https://gracedb.ligo.org/api/superevents/"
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


@dataclass
class Candidate:
    signal: Signal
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
    """
    Возвращает (mass_msun, note, components_str).
    """
    m1 = params.get("mass_1_source") or params.get("mass_1")
    m2 = params.get("mass_2_source") or params.get("mass_2")
    chirp = params.get("chirp_mass") or params.get("chirp_mass_source")
    q = params.get("q")
    z = float(params.get("redshift") or 0.0)

    if m1 is not None and m2 is not None:
        try:
            m1f, m2f = float(m1), float(m2)
            m_tot = m1f + m2f
            # если это уже source frame, z не делим повторно; иначе делим
            frame_note = "источник-фрейм (GraceDB)"
            return m_tot, frame_note, f"m1 ≈ {m1f:.1f} M☉, m2 ≈ {m2f:.1f} M☉"
        except Exception:
            pass

    if chirp is None:
        return None, "", ""

    try:
        chirp_f = float(chirp)
        if q is not None:
            m1f, m2f = masses_from_chirp(chirp_f, float(q))
            m_tot = (m1f + m2f) / (1 + z) if z else (m1f + m2f)
            return (
                m_tot,
                f"chirp mass + q={float(q):.2f}",
                f"m1 ≈ {m1f/(1+z) if z else m1f:.1f} M☉, "
                f"m2 ≈ {m2f/(1+z) if z else m2f:.1f} M☉",
            )
        m_tot = chirp_f / (1 + z) if z else chirp_f
        return m_tot, "chirp mass (без q)", "индивидуальные массы не оценены"
    except Exception:
        return None, "", ""


# ============================================================================
# SIMBAD CROSSMATCH
# ============================================================================

@st.cache_data(ttl=3600, show_spinner=False)
def simbad_cone(ra: float, dec: float, radius_arcsec: float) -> list[dict]:
    radius_deg = radius_arcsec / 3600.0
    query = (
        "SELECT main_id, ra, dec, otype FROM basic "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra}, {dec}, {radius_deg})) = 1"
    )
    try:
        r = requests.get(
            SIMBAD_TAP,
            params={"REQUEST": "doQuery", "LANG": "ADQL",
                    "FORMAT": "json", "QUERY": query},
            timeout=20,
        )
        r.raise_for_status()
        data = r.json()
        cols = [c["name"] for c in data.get("metadata", [])]
        return [dict(zip(cols, row)) for row in data.get("data", [])]
    except Exception:
        return []


# ============================================================================
# GRACEDB POLL + ДЕТАЛИ СОБЫТИЯ
# ============================================================================

def parse_iso_ts(s: Optional[str]) -> float:
    if not s:
        return 0.0
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


@st.cache_data(ttl=30, show_spinner=False)
def gracedb_poll(since_iso: str, limit: int = 30) -> list[dict]:
    """
    Берем последние superevents без сложного query (GraceDB отдаёт 400 на created:>),
    фильтруем по времени локально.
    """
    try:
        r = requests.get(
            GRACEDB_URL,
            params={"format": "json", "count": 100},
            timeout=25,
        )
        r.raise_for_status()
        events = r.json().get("superevents", [])
    except Exception as exc:
        st.error(f"GraceDB ошибка: {exc}")
        return []

    since_ts = parse_iso_ts(since_iso)
    out: list[dict] = []
    for ev in events:
        ts = parse_iso_ts(ev.get("created"))
        if ts >= since_ts:
            ev_copy = dict(ev)
            ev_copy["_ts"] = ts
            out.append(ev_copy)

    out.sort(key=lambda e: e.get("_ts", 0), reverse=True)
    return out[:limit]


@st.cache_data(ttl=300, show_spinner=False)
def fetch_event_details(event_url: Optional[str]) -> dict:
    if not event_url:
        return {}
    try:
        r = requests.get(event_url, timeout=15)
        if r.ok:
            return r.json()
    except Exception:
        pass
    return {}


# ============================================================================
# КЛАССИФИКАЦИЯ И СКОРИНГ
# ============================================================================

CHECKLIST = {
    "gracedb": [
        "Проверить FAR и p_astro в GraceDB",
        "Скачать skymap, пересечь с каталогами (SIMBAD/NED)",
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


def classify_and_score(sig: Signal, has_catalog_hit: bool) -> Candidate:
    cand = Candidate(signal=sig, catalog_hit=has_catalog_hit)
    p = sig.parameters

    # --- скоринг ---
    if not has_catalog_hit:
        cand.novelty_score += 2
        cand.reasons.append("нет совпадений в каталогах (+2)")
    else:
        cand.reasons.append("есть совпадение в каталоге — проверить вручную")

    far = p.get("far")
    if far is not None:
        try:
            if float(far) < 1e-7:
                cand.novelty_score += 1
                cand.reasons.append(f"низкий FAR={float(far):.2e} (+1)")
        except Exception:
            pass

    p_astro = p.get("p_astro")
    if p_astro is not None:
        try:
            if float(p_astro) > 0.9:
                cand.novelty_score += 1
                cand.reasons.append(f"высокий p_astro={float(p_astro):.2f} (+1)")
        except Exception:
            pass

    labels = [str(x).upper() for x in (p.get("labels") or [])]
    if any("TERRESTRIAL" in l for l in labels):
        cand.disqualified = True
        cand.reasons.append("метка Terrestrial — не астрофизический сигнал")

    # --- классификация ---
    if sig.channel == "gracedb":
        why: list[str] = []
        if far is not None:
            try:
                if float(far) < 1e-8:
                    why.append(f"FAR={float(far):.1e}")
            except Exception:
                pass
        if p_astro is not None:
            try:
                if float(p_astro) > 0.9:
                    why.append(f"p_astro={float(p_astro):.2f}")
            except Exception:
                pass
        if any("BBH" in l for l in labels):
            why.append("метка BBH")
        if any("BNS" in l for l in labels):
            why.append("метка BNS")
        if any("NSBH" in l for l in labels):
            why.append("метка NSBH")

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
    ev_url = links.get("preferred_event") or links.get("event")
    details = fetch_event_details(ev_url)

    # GraceDB иногда кладёт параметры в details или в extra/parameters
    extra = details.get("extra") or {}
    params_block = details.get("parameters") or {}

    def pick(key: str):
        for src in (details, extra, params_block, ev):
            if key in src and src[key] is not None:
                return src[key]
        return None

    params = {
        "superevent_id": ev.get("superevent_id"),
        "far": ev.get("far"),
        "p_astro": ev.get("p_astro"),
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

    ra = pick("ra")
    dec = pick("dec")
    error_deg = pick("error_deg")

    sig = Signal(
        channel="gracedb",
        timestamp=ts,
        ra=float(ra) if ra is not None else None,
        dec=float(dec) if dec is not None else None,
        error_deg=float(error_deg) if error_deg is not None else None,
        parameters=params,
        source_id=ev.get("superevent_id"),
    )

    # crossmatch по SIMBAD, если есть координаты
    cat_hit = False
    cat_name = None
    cat_details = "координат нет — crossmatch не выполнен"
    if sig.ra is not None and sig.dec is not None:
        try:
            radius = 3600.0 if sig.error_deg is None else max(60.0, sig.error_deg * 3600.0)
            hits = simbad_cone(sig.ra, sig.dec, radius)
            cat_hit = bool(hits)
            cat_name = hits[0].get("main_id") if hits else None
            cat_details = (
                f"{len(hits)} объектов" if hits
                else f"не найдено (радиус {radius:.0f}\")"
            )
        except Exception as exc:
            cat_details = f"ошибка SIMBAD: {exc}"

    cand = classify_and_score(sig, cat_hit)
    cand.catalog_name = cat_name
    cand.catalog_details = cat_details
    return cand


# ============================================================================
# ДЕМО-СИГНАЛ (если нет живых событий)
# ============================================================================

def demo_candidate() -> Candidate:
    sig = Signal(
        channel="gracedb",
        timestamp=datetime.now(timezone.utc).timestamp(),
        ra=123.45,
        dec=-21.3,
        error_deg=0.1,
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
    )
    cand = classify_and_score(sig, has_catalog_hit=False)
    cand.catalog_name = None
    cand.catalog_details = "демо-режим (без сети)"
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

    title = f"{border} {sig.source_id or 'без id'}  ·  score={cand.novelty_score}"
    with st.expander(title, expanded=cand.novelty_score >= 3):
        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown(f"**Канал:** `{sig.channel}`")
            st.markdown(f"**Гипотеза:** {cand.hypothesis}")
            st.markdown(f"**Уверенность:** {cand.confidence}")
            if cand.alternatives:
                st.markdown(f"**Альтернативы:** {'; '.join(cand.alternatives)}")
            if cand.disqualified:
                st.error("⛔ Дисквалифицирован")

        with col2:
            if sig.ra is not None and sig.dec is not None:
                st.markdown(f"**RA / Dec:** {sig.ra:.4f} / {sig.dec:.4f}")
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
                st.markdown("**Масса:** не указана в данных GraceDB")

        st.markdown("**Причины скоринга:**")
        for r in cand.reasons:
            st.markdown(f"- {r}")

        st.markdown("**Кросс-матч:**")
        if cand.catalog_hit:
            st.success(f"Найдено: {cand.catalog_name} — {cand.catalog_details}")
        else:
            st.info(f"Не найдено: {cand.catalog_details}")

        st.markdown("**Чек-лист:**")
        key_base = f"chk_{sig.source_id}_{abs(hash(cand.hypothesis))}"
        for i, item in enumerate(cand.checklist):
            st.checkbox(item, key=f"{key_base}_{i}")

        with st.form(f"alert_form_{sig.source_id}"):
            st.text_area(
                "Черновик заявки (GCN/ATel):",
                value=(
                    f"Subject: Candidate {sig.source_id}\n\n"
                    f"Channel: {sig.channel}\n"
                    f"Hypothesis: {cand.hypothesis}\n"
                    f"Mass: {cand.mass_msun:.2f} M☉\n" if cand.mass_msun else
                    f"Subject: Candidate {sig.source_id}\n\n"
                    f"Channel: {sig.channel}\n"
                    f"Hypothesis: {cand.hypothesis}\n"
                    f"Mass: n/a\n"
                ) + (
                    f"r_g: {cand.rg_km:,.1f} km\n" if cand.rg_km else ""
                ) + (
                    f"Checklist: {len(cand.checklist)} items\n"
                    "(Черновик — проверить вручную перед отправкой)"
                ),
                height=120,
            )
            st.form_submit_button("📋 Скопировать (человек отправляет)")


def main() -> None:
    st.title("🔭 Signal Hunter")
    st.caption(
        "Ловит сигналы, сверяет с каталогами, оценивает новизну, "
        "считает массу в M☉ и гравитационный радиус, выдаёт чек-лист и черновик заявки."
    )

    with st.sidebar:
        st.header("⚙️ Настройки")
        channel = st.selectbox("Канал", ["gracedb", "chime_voevent", "tart_raw"])
        if channel != "gracedb":
            st.info("Этот адаптер в разработке. Пока работает GraceDB.")

        hours = st.slider("За сколько часов смотреть", 1, 168, 24)
        limit = st.slider("Максимум событий", 5, 100, 30)
        min_score = st.slider("Мин. novelty score", 0, 5, 0)
        show_dq = st.checkbox("Показать дисквалифицированные", value=False)
        demo_mode = st.checkbox("Показать демо-кандидата", value=False)

        if st.button("🔄 Опросить GraceDB", type="primary"):
            st.cache_data.clear()

        st.divider()
        st.caption("v0.4 · Streamlit Community Cloud")
        st.caption("⚠️ Выдаёт кандидатов, не подтверждённые открытия.")

    since_dt = datetime.now(timezone.utc) - timedelta(hours=hours)
    since = since_dt.strftime("%Y-%m-%dT%H:%M:%S")

    candidates: list[Candidate] = []

    if demo_mode:
        candidates.append(demo_candidate())

    with st.spinner("Опрашиваю GraceDB..."):
        events = gracedb_poll(since, limit=limit)

    if not events and not demo_mode:
        st.warning(
            "Событий не найдено за указанный период. "
            "Увеличь окно часов, нажми «Опросить GraceDB» или включи «Показать демо-кандидата»."
        )
    elif events:
        st.success(f"Найдено {len(events)} superevents (с {since} UTC)")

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

    filtered.sort(key=lambda c: (-c.novelty_score, c.signal.timestamp), reverse=False)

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
                "гипотеза": c.hypothesis,
                "уверенность": c.confidence,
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
