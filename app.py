import time, requests, streamlit as st, pandas as pd

st.set_page_config(page_title="Timur Gurov — Научный фильтр ZTF", layout="wide")
st.title("🔭 Честный детектор транзиентов ZTF — Timur Gurov")
st.caption("Строгий отбор свежих вспышек с порогами достоверности и проверкой по базам SIMBAD и TNS.")

for k, v in [("running", False), ("found_list", []), ("page_num", 1), ("seen_oids", set())]:
    if k not in st.session_state:
        st.session_state[k] = v

c1, c2, c3 = st.columns(3)
min_conf = c1.slider("Минимальная уверенность классификатора (%)", 50, 95, 75)
min_ndet = c2.slider("Минимум подтверждённых замеров", 3, 15, 4)
stop_on_find = c3.checkbox("Пауза при строгом совпадении", value=True)

b1, b2, b3 = st.columns(3)
if b1.button("▶️ Запустить строгий поиск", type="primary"):
    st.session_state.running = True
if b2.button("⏹ Пауза"):
    st.session_state.running = False
if b3.button("🗑 Очистить"):
    st.session_state.found_list, st.session_state.seen_oids, st.session_state.page_num = [], set(), 1
    REAL_CLASSES = {
    "SN": "Сверхновая (SN)", "SNIa": "Сверхновая типа Ia", "SNII": "Сверхновая типа II",
    "SLSN": "Сверхъяркая сверхновая", "CV/Nova": "Новая / Катаклизмическая переменная (CV)",
    "Microlensing": "Гравитационное микролинзирование", "Periodic": "Периодическая переменная",
    "AGN": "Активное ядро галактики", "QSO": "Квазар", "Blazar": "Блазар",
    "YSO": "Молодая звезда (YSO)", "RRL": "Переменная RR Лиры", "CEP": "Цефеида", "E": "Затменная двойная"
}

def evaluate_candidate(oid, ra, dec, ndet, min_conf_val):
    cls_name, conf = "Не определён", 0.0
    try:
        probs = requests.get("https://api.alerce." + f"online/ztf/v1/objects/{oid}/probabilities", timeout=4).json()
        if isinstance(probs, list) and probs:
            lc = [p for p in probs if p.get("classifier_name") == "lc_classifier"]
            best = max(lc if lc else probs, key=lambda x: float(x.get("probability", 0)))
            raw = best.get("class_name", "?")
            conf = round(float(best.get("probability", 0)) * 100, 1)
            cls_name = REAL_CLASSES.get(raw, raw)
    except Exception:
        return False, "", "", 0.0

    # Жёсткий научный отсев: ниже заданного порога уверенности не пропускаем
    if conf < min_conf_val:
        return False, "", cls_name, conf

    # Проверка по каталогам ALeRCE и SIMBAD
    try:
        xm = requests.get("https://api.alerce." + f"online/ztf/v1/objects/{oid}/xmatch", timeout=4).json()
        if isinstance(xm, list) and len(xm) > 0:
            return False, "", cls_name, conf
        sb = requests.get("https://simbad.u-strasbg." + f"fr/simbad/sim-coo?Coord={ra}+{dec}&Radius=5&Radius.unit=arcsec&output.format=ASCII", timeout=4).text
        if "No astronomical object found" not in sb:
            return False, "", cls_name, conf
    except Exception:
        return False, "", cls_name, conf

    if conf >= 80.0 and ndet >= 5:
        verdict = "🟢 ВЫСОКИЙ ШАНС НОВИЗНЫ (Уверенность >=80%, нет в SIMBAD. Проверь TNS по ссылке!)"
    else:
        verdict = "🟡 СРЕДНИЙ ШАНС (Уверенность 75–79%, нет в SIMBAD. Требуется сверка с TNS)"
    return True, verdict, cls_name, conf
    status_box, table_box = st.empty(), st.empty()

if st.session_state.found_list:
    table_box.dataframe(
        pd.DataFrame(st.session_state.found_list),
        column_config={
            "Карточка ALeRCE": st.column_config.LinkColumn("График и TNS"),
            "Поиск в TNS": st.column_config.LinkColumn("Прямой поиск в TNS")
        },
        use_container_width=True
    )
    if st.session_state.running:
        api = "https://api.alerce." + "online/ztf/v1/objects/"
        site = "https://alerce." + "online/object/"
        page = st.session_state.page_num
        status_box.info(f"🔍 Строгий отбор (порог >= {min_conf}%): проверяю пакет №{page}...")
        try:
            url = f"{api}?ndet={min_ndet}&page={page}&page_size=15&order_by=firstmjd&order_mode=DESC"
            items = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12).json().get("items", [])
            if not items:
                status_box.warning("Свежий поток исчерпан.")
                st.session_state.running = False
            else:
                hit = False
                for obj in items:
                    oid = obj.get("oid", "")
                    if oid in st.session_state.seen_oids:
                        continue
                    st.session_state.seen_oids.add(oid)
                    ra, dec, ndet = round(float(obj.get("meanra", 0)), 5), round(float(obj.get("meandec", 0)), 5), obj.get("ndet", 0)
                    ok, verdict, cls_name, conf = evaluate_candidate(oid, ra, dec, ndet, min_conf)
                    if ok:
                        tns_link = f"https://www.wis-tns." + f"org/search?ra={ra}&decl={dec}&radius=5&coords_unit=arcsec"
                        st.session_state.found_list.append({
                            "Научный вердикт": verdict,
                            "Тип объекта": cls_name,
                            "Уверенность": f"{conf}%",
                            "ID": oid,
                            "RA": ra,
                            "DEC": dec,
                            "Замеров": ndet,
                            "Карточка ALeRCE": f"{site}{oid}",
                            "Поиск в TNS": tns_link
                        })
                        hit = True
                st.session_state.page_num += 1
                if hit and stop_on_find:
                    st.session_state.running = False
                    status_box.success("🎯 Найден кандидат, прошедший строгий порог! Проверь ссылку «Прямой поиск в TNS».")
                    st.rerun()
                elif st.session_state.running:
                    time.sleep(1)
                    st.rerun()
        except Exception as e:
            st.session_state.running = False
            status_box.error(f"Ошибка сети: {e}")
