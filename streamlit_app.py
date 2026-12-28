"""
Signal Hunter — Streamlit app.
Deploy on share.streamlit.io: подключи GitHub-репозиторий с этим файлом.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import requests
import streamlit as st

# ============================================================================
# КОНСТАНТЫ
# ============================================================================

GM_SUN_OVER_C2_KM = 1.476625
SCHWARZSCHILD_KM_PER_MSUN = 2.0 * GM_SUN_OVER_C2_KM  # ≈ 2.953 км/ M⊙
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
    rg_km: Optional[float] = None
    rg_au: Optional[float] = None
    mass_note: str = ""
    disqualified: bool = False


# ============================================================================
# ФИЗИКА: МАССА И РАЗМЕР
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


def mass_from_gw(params: dict) -> tuple[Optional[float], str]:
    chirp = params.get("chirp_mass")
    if chirp is None:
        return None, ""
    q = params.get("q")
    z = float(params.get("redshift") or 0.0)
    if q is None:
        m = chirp / (1 + z) if z else chirp
        return m, f"chirp mass, {'source' if z else 'detector'} frame"
    try:
        m1, m2 = masses_from_chirp(chirp, q)
        m_tot = (m1 + m2) / (1 + z) if z else (m1 + m2)
        return m_tot, (f"chirp+q={q:.2f} → m1≈{m1/(1+z):.1f}, "
                       f"m2≈{m2/(1+z):.1f} M☉")
    except Exception:
        return chirp, "chirp mass"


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
# GRACEDB POLL
# ============================================================================

@st.cache_data(ttl=30, show_spinner=False)
def gracedb_poll(since_iso: str, limit: int = 30) -> list[dict]:
    try:
        r = requests.get(
            GRACEDB_URL,
            params={"query": f"created:>{since_iso}",
                    "orderby": "created", "format": "json", "count": limit},
            timeout=25,
        )
        r.raise_for_status()
        return r.json().get("superevents", [])
    except Exception as exc:
        st.error(f"GraceDB ошибка: {exc}")
        return []


# ============================================================================
# КЛАССИФИКАЦИЯ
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
    if far is not None and far < 1e-7:
        cand.novelty_score += 1
        cand.reasons.append(f"низкий FAR={far:.2e} (+1)")

    p_astro = p.get("p_astro")
    if p_astro is not None and p_astro > 0.9:
        cand.novelty_score += 1
        cand.reasons.append(f"высокий p_astro={p_astro:.2f} (+1)")

    labels = [str(x).upper() for x in (p.get("labels") or [])]
    if any("TERRESTRIAL" in l for l in labels):
        cand.disqualified = True
        cand.reasons.append("метка Terrestrial — не астрофизический сигнал")

    # --- классификация ---
    if sig.channel == "gracedb":
        why: list[str] = []
        if far is not None and far < 1e-8:
            why.append(f"FAR={far:.1e}")
        if p_astro is not None and p_astro > 0.9:
            why.append(f"p_astro={p_astro:.2f}")
        if any("BBH" in l for l in labels):
            why.append("метка BBH")
        if why:
            cand.hypothesis = "кандидат в GW-слияние"
            cand.confidence = "средняя"
            cand.reasons.extend([f"признак: {w}" for w in why])
        else:
            cand.hypothesis = "GW-алерт без сильных признаков"
            cand.confidence = "низкая"
        cand.alternatives = ["шум / инструментальный артефакт",
                             "известное событие (проверить GWTC)"]

        m, note = mass_from_gw(p)
        if m:
            cand.mass_msun = m
            cand.rg_km = rg_km(m)
            cand.rg_au = rg_au(m)
            cand.mass_note = note

    cand.checklist = CHECKLIST.get(sig.channel, ["Требуется ручная проверка"])
    return cand


# ============================================================================
# UI
# ============================================================================

def render_card(cand: Candidate) -> None:
    sig = cand.signal
    border = "🔴" if cand.disqualified else ("🟢" if cand.novelty_score >= 3 else "🟡")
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
            if sig.ra is not None:
                st.markdown(f"**RA / Dec:** {sig.ra:.4f} / {sig.dec:.4f}")
            if cand.mass_msun is not None:
                st.markdown(f"**Масса:** {cand.mass_msun:.2f} M☉")
                st.markdown(f"**r_g:** {cand.rg_km:,.1f} км  ({cand.rg_au:.4f} а.е.)")
                if cand.mass_note:
                    st.caption(cand.mass_note)

        st.markdown("**Причины скоринга:**")
        for r in cand.reasons:
            st.markdown(f"- {r}")

        st.markdown("**Кросс-матч:**")
        if cand.catalog_hit:
            st.success(f"Найдено: {cand.catalog_name} — {cand.catalog_details}")
        else:
            st.info(f"Не найдено: {cand.catalog_details}")

        st.markdown("**Чек-лист:**")
        for item in cand.checklist:
            st.checkbox(item, key=f"chk_{sig.source_id}_{item[:30]}")

        with st.form(f"alert_form_{sig.source_id}"):
            st.text_area("Черновик заявки (GCN/ATel):",
                         value=(
                             f"Subject: Candidate {sig.source_id}\n\n"
                             f"Channel: {sig.channel}\n"
                             f"Hypothesis: {cand.hypothesis}\n"
                             f"Mass: {cand.mass_msun} M☉\n"
                             f"Checklist: {len(cand.checklist)} items\n"
                             f"(Черновик — проверить вручную перед отправкой)"
                         ),
                         height=120)
            st.form_submit_button("📋 Скопировать (человек отправляет)")


def process_superevent(ev: dict) -> Candidate:
    ts_iso = ev.get("created")
    ts = 0.0
    if ts_iso:
        try:
            ts = datetime.fromisoformat(ts_iso.replace("Z", "+00:00")).timestamp()
        except Exception:
            pass

    params = {
        "superevent_id": ev.get("superevent_id"),
        "far": ev.get("far"),
        "p_astro": ev.get("p_astro"),
        "labels": list(ev.get("labels", [])),
        "preferred_event": ev.get("preferred_event"),
    }
    sig = Signal(channel="gracedb", timestamp=ts, parameters=params,
                 source_id=ev.get("superevent_id"))

    # crossmatch по координатам, если есть
    cat_hit = False
    cat_name = None
    cat_details = "координат нет — crossmatch не выполнен"
    ra = ev.get("ra"); dec = ev.get("dec")
    if ra is not None and dec is not None:
        try:
            hits = simbad_cone(float(ra), float(dec), 3600.0)
            cat_hit = bool(hits)
            cat_name = hits[0].get("main_id") if hits else None
            cat_details = f"{len(hits)} объектов в 1°" if hits else "не найдено в 1°"
        except Exception as exc:
            cat_details = f"ошибка: {exc}"

    cand = classify_and_score(sig, cat_hit)
    cand.catalog_name = cat_name
    cand.catalog_details = cat_details
    return cand


def main() -> None:
    st.title("🔭 Signal Hunter")
    st.caption("Ловит сигналы, сверяет с каталогами, оценивает новизну, "
               "считает массу и радиус, выдаёт чек-лист и черновик заявки.")

    # --- Sidebar ---
    with st.sidebar:
        st.header("⚙️ Настройки")
        channel = st.selectbox("Канал", ["gracedb", "chime_voevent", "tart_raw"])
        if channel != "gracedb":
            st.info("Этот адаптер в разработке. Пока работает GraceDB.")

        hours = st.slider("За сколько часов смотреть", 1, 168, 24)
        limit = st.slider("Максимум событий", 5, 100, 30)
        min_score = st.slider("Мин. novelty score", 0, 5, 0)
        show_dq = st.checkbox("Показать дисквалифицированные", value=False)

        if st.button("🔄 Опросить GraceDB", type="primary"):
            st.cache_data.clear()

        st.divider()
        st.caption("v0.3 · Streamlit Community Cloud")
        st.caption("⚠️ Выдаёт кандидатов, не подтверждённые открытия.")

    # --- Main ---
    since = (datetime.now(timezone.utc) - __import__("datetime").timedelta(hours=hours)
             ).strftime("%Y-%m-%dT%H:%M:%S")

    with st.spinner("Опрашиваю GraceDB..."):
        events = gracedb_poll(since, limit=limit)

    if not events:
        st.warning("Событий не найдено за указанный период. "
                   "Попробуй увеличить окно или нажать «Опросить».")
        return

    st.success(f"Найдено {len(events)} superevents (since {since})")

    candidates = []
    for ev in events:
        try:
            cand = process_superevent(ev)
            candidates.append(cand)
        except Exception as exc:
            st.error(f"Ошибка обработки {ev.get('superevent_id')}: {exc}")

    # фильтрация
    filtered = [c for c in candidates
                if c.novelty_score >= min_score
                and (show_dq or not c.disqualified)]

    if not filtered:
        st.info("Ни один кандидат не прошёл фильтр.")
        return

    # сортировка: сначала с высоким score
    filtered.sort(key=lambda c: (-c.novelty_score, c.signal.timestamp))

    # --- Tabs ---
    tab1, tab2 = st.tabs(["🟢 Кандидаты", "📊 Сводка"])

    with tab1:
        for c in filtered:
            render_card(c)

    with tab2:
        st.subheader("Распределение по score")
        score_counts = {}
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
    st.caption("Черновик заявки — только для копирования. Отправку делает человек. "
               "Не является научным открытием до независимой проверки.")


if __name__ == "__main__":
    main()
