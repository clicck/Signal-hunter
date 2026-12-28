import time
import streamlit as st
import pandas as pd
import requests

st.set_page_config(page_title="Timur Gurov — Детектор сигналов", layout="wide")
st.title("🛰️ Частный авто-детектор сигналов — Timur Gurov")
st.write("Непрерывный поиск нейтронных звёзд, двойных пульсаров, чёрных дыр и вспышек с проверкой новизны и авторства.")

for k, v in [("running", False), ("found_list", []), ("page_num", 1), ("seen_oids", set())]:
    if k not in st.session_state:
        st.session_state[k] = v

mode = st.selectbox("Что ищем в потоке неба:", [
    "Свежие сигналы из всех категорий (с автоопределением типа)",
    "Двойные пульсары / нейтронные звёзды / катаклизмические (CV/Nova)",
    "Сверхбыстрые периодические системы / пульсации (Periodic)",
    "Блуждающие чёрные дыры и гравитационные линзы (Microlensing)",
    "Вспышки сверхновых и новых звёзд (SN)"
])
c1, c2, c3 = st.columns(3)
min_ndet = c1.slider("Минимум замеров (отсев шума)", 2, 15, 3)
stop_on_find = c2.checkbox("Пауза при находке свободного объекта", value=True)
if c3.button("🗑 Очистить таблицу"):
    st.session_state.found_list, st.session_state.seen_oids, st.session_state.page_num = [], set(), 1

b1, b2 = st.columns(2)
if b1.button("▶️ Запустить непрерывный автопоиск", type="primary"):
    st.session_state.running = True
if b2.button("⏹ Остановить поиск"):
    st.session_state.running = False

CLASSES = {
    "CV/Nova": "⚡ Двойная с нейтронной звездой / белым карликом",
    "Periodic": "🌀 Сверхбыстрая периодическая система / кандидат в пульсар",
    "Microlensing": "🕳️ Блуждающая чёрная дыра / гравитационная линза",
    "SN": "💥 Вспышка сверхновой (взрыв массивной звезды)",
    "SNIa": "💥 Сверхновая типа Ia (взрыв белого карлика)",
    "SNII": "💥 Сверхновая типа II (коллапс в нейтронную звезду / ЧД)",
    "SLSN": "🔥 Сверхъяркая сверхновая (рождение магнетара)",
    "AGN": "🌌 Активное ядро галактики (сверхмассивная ЧД)",
    "QSO": "🌌 Квазар (далёкая сверхмассивная ЧД)",
    "Blazar": "⚡ Блазар (джет чёрной дыры на Землю)",
    "YSO": "✨ Молодая формирующаяся звезда",
    "RRL": "💫 Пульсирующая звезда RR Лиры",
    "CEP": "💫 Цефеида",
    "E": "🌗 Затменная двойная система"
}
def guess_nature(oid):
    try:
        u = "https://api.alerce." + f"online/ztf/v1/objects/{oid}/probabilities"
        probs = requests.get(u, timeout=5).json()
        if isinstance(probs, list) and probs:
            lc = [p for p in probs if p.get("classifier_name") == "lc_classifier"]
            best = max(lc if lc else probs, key=lambda x: float(x.get("probability", 0)))
            cls, conf = best.get("class_name", "?"), round(float(best.get("probability", 0)) * 100, 1)
            return f"{CLASSES.get(cls, f'Редкий транзиент ({cls})')} [{conf}%]", conf
    except Exception:
        pass
    return "Свежий неклассифицированный сигнал", 0.0

def check_novelty_and_authorship(oid, ra, dec, ndet, conf):
    try:
        xm = requests.get("https://api.alerce." + f"online/ztf/v1/objects/{oid}/xmatch", timeout=5).json()
        if isinstance(xm, list) and xm:
            return False, "", ""
        atnf = requests.get("https://cds.unistra." + f"fr/viz-bin/asu-tsv?-source=B/psr&-c={ra}+{dec}&-c.rd=0.1&-out=PSRJ", timeout=5).text
        if len([l for l in atnf.splitlines() if l and not l.startswith(("#", "-"))]) > 2:
            return False, "", ""
        sb = requests.get("https://simbad.u-strasbg." + f"fr/simbad/sim-coo?Coord={ra}+{dec}&Radius=5&Radius.unit=arcsec&output.format=ASCII", timeout=5).text
        if "No astronomical object found" in sb:
            if ndet >= 5 and conf >= 40:
                verdict = "🏆 ВЫСОКИЙ ШАНС НОВИЗНЫ! Свободен во всех базах — можно подавать в TNS на имя Timur Gurov"
            elif ndet >= 3:
                verdict = "✅ СКОРЕЕ ВСЕГО НОВЫЙ (Нет в ATNF/SIMBAD). Сверь с TNS и подавай на Timur Gurov"
            else:
                verdict = "⚠️ Мало замеров (нужно подождать ещё 1-2 ночи наблюдений, но в базах пусто)"
            return True, "🔥 СВОБОДЕН", verdict
        return False, "", ""
    except Exception:
        return False, "", ""
        status_box, table_box = st.empty(), st.empty()
if st.session_state.found_list:
    table_box.dataframe(pd.DataFrame(st.session_state.found_list), column_config={"Карточка": st.column_config.LinkColumn("Открыть и подать в TNS")}, use_container_width=True)
status_box, table_box = st.empty(), st.empty()
if st.session_state.found_list:
    table_box.dataframe(pd.DataFrame(st.session_state.found_list), column_config={"Карточка": st.column_config.LinkColumn("Открыть и подать в TNS")}, use_container_width=True)
if st.session_state.running:
    api = "https://api.alerce." + "online/ztf/v1/objects/"
    site = "https://alerce." + "online/object/"
    page = st.session_state.page_num
    status_box.info(f"🔄 Автопоиск активен... Сканирую пакет неба №{page} (нажми «⏹ Остановить поиск» для паузы)")
    try:
        if "Свежие сигналы из всех" in mode:
            url = f"{api}?ndet={min_ndet}&page={page}&page_size=15&order_by=firstmjd&order_mode=DESC"
        else:
            cmap = {"Двойные пульсары / нейтронные звёзды / катаклизмические (CV/Nova)": "CV/Nova", "Сверхбыстрые периодические системы / пульсации (Periodic)": "Periodic", "Блуждающие чёрные дыры и гравитационные линзы (Microlensing)": "Microlensing", "Вспышки сверхновых и новых звёзд (SN)": "SN"}
            url = f"{api}?classifier=lc_classifier&class={cmap[mode]}&probability=0.15&ndet={min_ndet}&page={page}&page_size=15&order_by=firstmjd&order_mode=DESC"
        items = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15).json().get("items", [])
        if not items:
            status_box.warning("Конец свежего потока по этому фильтру.")
            st.session_state.running = False
        else:
            hit = False
            for obj in items:
                oid = obj.get("oid", "")
                if oid in st.session_state.seen_oids:
                    continue
                st.session_state.seen_oids.add(oid)
                ra, dec, ndet = round(float(obj.get("meanra", 0)), 5), round(float(obj.get("meandec", 0)), 5), obj.get("ndet", 0)
                nature, conf = guess_nature(oid)
                is_new, badge, verdict = check_novelty_and_authorship(oid, ra, dec, ndet, conf)
                if is_new:
                    st.session_state.found_list.append({"Статус": badge, "Вердикт и твоё авторство": verdict, "Что это скорее всего": nature, "ID": oid, "RA": ra, "DEC": dec, "Замеров": ndet, "Карточка": f"{site}{oid}"})
                    hit = True
            st.session_state.page_num += 1
            if hit and stop_on_find:
                st.session_state.running = False
                status_box.success("🎯 Пойман новый свободный кандидат! Автопоиск на паузе.")
                st.rerun()
            elif st.session_state.running:
                time.sleep(1.5)
                st.rerun()
    except Exception as e:
        st.session_state.running = False
        status_box.error(f"Сбой связи: {e}")
        if st.session_state.found_list:
    df_export = pd.DataFrame(st.session_state.found_list)
    csv_data = df_export.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="📥 Скачать все находки в таблицу (Excel / CSV)",
        data=csv_data,
        file_name="Timur_Gurov_signals.csv",
        mime="text/csv"
    )
    if not st.session_state.running:
        st.components.v1.html(
            """<script>
            try {
                var ctx = new (window.AudioContext || window.webkitAudioContext)();
                var osc = ctx.createOscillator();
                osc.type = 'sine'; osc.frequency.setValueAtTime(880, ctx.currentTime);
                osc.connect(ctx.destination); osc.start(); osc.stop(ctx.currentTime + 0.35);
            } catch(e) {}
            </script>""",
            height=0
        )
        
