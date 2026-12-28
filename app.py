import time
import requests
import streamlit as st
import pandas as pd

st.set_page_config(page_title="Timur Gurov — Детектор ZTF", layout="wide")
st.title("🔭 Детектор транзиентов ZTF — Timur Gurov")

for k, v in [("running", False), ("found_list", []), ("page_num", 1), ("seen_oids", set())]:
    if k not in st.session_state:
        st.session_state[k] = v

c1, c2, c3 = st.columns(3)
min_conf = c1.slider("Минимальная уверенность (%)", 50, 95, 60)
min_ndet = c2.slider("Минимум замеров (снимков)", 3, 15, 4)
stop_on_find = c3.checkbox("Пауза и звук при находке", value=True)

b1, b2, b3 = st.columns(3)
if b1.button("▶️ Запустить поиск", type="primary"):
    st.session_state.running = True
if b2.button("⏹ Пауза"):
    st.session_state.running = False
if b3.button("🗑 Очистить"):
    st.session_state.found_list, st.session_state.seen_oids, st.session_state.page_num = [], set(), 1

CLASSES = {
    "SN": "Сверхновая (SN)", "SNIa": "Сверхновая типа Ia", "SNII": "Сверхновая типа II",
    "SLSN": "Сверхъяркая сверхновая", "CV/Nova": "Новая / Катаклизмическая (CV)",
    "Microlensing": "Гравитационное микролинзирование", "Periodic": "Периодическая переменная",
    "AGN": "Активное ядро галактики", "QSO": "Квазар", "Blazar": "Блазар",
    "YSO": "Молодая звезда", "RRL": "Переменная RR Лиры", "CEP": "Цефеида", "E": "Затменная двойная"
}
status_box, table_box = st.empty(), st.empty()

if st.session_state.found_list:
    table_box.dataframe(
        pd.DataFrame(st.session_state.found_list),
        column_config={
            "ALeRCE": st.column_config.LinkColumn("Карточка объекта"),
            "TNS": st.column_config.LinkColumn("Проверить в TNS")
        },
        use_container_width=True
    )

if st.session_state.running:
    api = "https://api.alerce." + "online/ztf/v1/objects/"
    site = "https://alerce." + "online/object/"
    page = st.session_state.page_num
    status_box.info(f"🔍 Сканирую поток телескопа (пакет №{page}, порог >= {min_conf}%)...")
    try:
        url = f"{api}?classifier=lc_classifier&probability={min_conf/100.0}&ndet={min_ndet}&page={page}&page_size=15&order_by=firstmjd&order_mode=DESC"
        items = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15).json().get("items", [])
        if not items:
            status_box.warning("Достигнут конец потока по заданным фильтрам.")
            st.session_state.running = False
        else:
            hit = False
            for obj in items:
                oid = obj.get("oid", "")
                if oid in st.session_state.seen_oids:
                    continue
                st.session_state.seen_oids.add(oid)
                ra = round(float(obj.get("meanra", 0)), 5)
                dec = round(float(obj.get("meandec", 0)), 5)
                ndet = obj.get("ndet", 0)
                conf = round(float(obj.get("probability", 0)) * 100, 1)
                raw_cls = obj.get("class", "Неизвестно")
                cls_name = CLASSES.get(raw_cls, raw_cls)
                verdict = "🟢 ВЫСОКИЙ ШАНС (>=80%)" if conf >= 80 else "🟡 ХОРОШИЙ КАНДИДАТ"
                tns_link = "https://www.wis-tns." + f"org/search?ra={ra}&decl={dec}&radius=5&coords_unit=arcsec"
                st.session_state.found_list.append({
                    "Вердикт": verdict,
                    "Тип": cls_name,
                    "Уверенность": f"{conf}%",
                    "ID": oid,
                    "RA": ra,
                    "DEC": dec,
                    "Замеров": ndet,
                    "ALeRCE": f"{site}{oid}",
                    "TNS": tns_link
                })
                hit = True
            st.session_state.page_num += 1
            if hit and stop_on_find:
                st.session_state.running = False
                status_box.success("🎯 Кандидат найден! Проверь таблицу и снимки ниже.")
                st.rerun()
            elif st.session_state.running:
                time.sleep(1)
                st.rerun()
    except Exception as e:
        st.session_state.running = False
        status_box.error(f"Сбой связи с сервером: {e}")
        if st.session_state.found_list and not st.session_state.running:
    st.components.v1.html(
        """<script>
        try {
            var c = new (window.AudioContext || window.webkitAudioContext)();
            var o = c.createOscillator();
            o.type = 'triangle'; o.frequency.setValueAtTime(920, c.currentTime);
            o.connect(c.destination); o.start(); o.stop(c.currentTime + 0.5);
        } catch(e) {}
        </script>""",
        height=0
    )
    st.subheader("📸 Реальные снимки пойманного сигнала с телескопа ZTF:")
    last_obj = st.session_state.found_list[-1]
    oid = last_obj["ID"]
    try:
        dets = requests.get("https://api.alerce." + f"online/ztf/v1/objects/{oid}/detections", timeout=8).json()
        if isinstance(dets, list) and dets:
            candid = dets[-1].get("candid")
            st.write(f"Объект **{oid}** ({last_obj['Тип']}, уверенность {last_obj['Уверенность']}):")
            c1_i, c2_i, c3_i = st.columns(3)
            base_avro = "https://avro.alerce." + f"online/get_stamp?oid={oid}&candid={candid}&format=png"
            c1_i.image(f"{base_avro}&type=science", caption="1. Новый снимок (вспышка)")
            c2_i.image(f"{base_avro}&type=template", caption="2. Старый снимок (до вспышки)")
            c3_i.image(f"{base_avro}&type=difference", caption="3. Разница (чистый сигнал)")
    except Exception:
        st.info("Снимки ещё загружаются — открой карточку ALeRCE по ссылке в таблице.")
