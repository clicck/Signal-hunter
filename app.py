import time
import requests
import streamlit as st
import pandas as pd

st.set_page_config(page_title="Timur Gurov — Авто-детектор ZTF 2026", layout="wide")
st.title("🔭 Непрерывный детектор транзиентов ZTF (2026) — Timur Gurov")
st.caption("Перебирает весь свежий поток 2026 года (ZTF26...) по кругу до нажатия кнопки остановки и подсвечивает зелёным супер-кандидатов.")

for k, v in [("running", False), ("found_list", []), ("page_num", 1), ("seen_oids", set()), ("last_super", None)]:
    if k not in st.session_state:
        st.session_state[k] = v

c1, c2 = st.columns(2)
min_conf = c1.slider("Минимальная уверенность классификатора (%)", 30, 95, 50)
min_ndet = c2.slider("Минимум подтверждённых замеров", 3, 15, 3)

b1, b2, b3 = st.columns(3)
if b1.button("▶️ Запустить автопоиск (до нажатия Паузы)", type="primary"):
    st.session_state.running = True
if b2.button("⏹ Остановить поиск"):
    st.session_state.running = False
if b3.button("🗑 Очистить список"):
    st.session_state.found_list, st.session_state.seen_oids, st.session_state.page_num, st.session_state.last_super = [], set(), 1, None

CLASSES = {
    "SN": "Сверхновая (SN)", "SNIa": "Сверхновая типа Ia", "SNII": "Сверхновая типа II",
    "SLSN": "Сверхъяркая сверхновая", "CV/Nova": "Новая / Катаклизмическая (CV)",
    "Microlensing": "Гравитационное микролинзирование", "Periodic": "Периодическая переменная",
    "AGN": "Активное ядро галактики", "QSO": "Квазар", "Blazar": "Блазар",
    "YSO": "Молодая звезда", "RRL": "Переменная RR Лиры", "CEP": "Цефеида", "E": "Затменная двойная"
}

def highlight_super(row):
    if "СУПЕР КАНДИДАТ" in str(row.get("Статус", "")):
        return ["background-color: #1b5e20; color: #ffffff; font-weight: bold"] * len(row)
    return [""] * len(row)

status_box = st.empty()
table_box = st.empty()
super_box = st.container()

def render_table():
    if st.session_state.found_list:
        df = pd.DataFrame(st.session_state.found_list)
        styled = df.style.apply(highlight_super, axis=1)
        table_box.dataframe(
            styled,
            column_config={
                "ALeRCE": st.column_config.LinkColumn("Карточка и график"),
                "TNS": st.column_config.LinkColumn("Проверить в TNS")
            },
            use_container_width=True
        )

render_table()

if st.session_state.last_super:
    s_obj = st.session_state.last_super
    with super_box:
        st.success(f"🔥 ПОЙМАН СУПЕР КАНДИДАТ: {s_obj['ID']} ({s_obj['Тип']}, {s_obj['Уверенность']}) — проверь ссылку TNS!")
        try:
            dets = requests.get("https://api.alerce." + f"online/ztf/v1/objects/{s_obj['ID']}/detections", timeout=8).json()
            if isinstance(dets, list) and dets:
                candid = dets[-1].get("candid")
                i1, i2, i3 = st.columns(3)
                base_avro = "https://avro.alerce." + f"online/get_stamp?oid={s_obj['ID']}&candid={candid}&format=png"
                i1.image(f"{base_avro}&type=science", caption="1. Новый снимок (вспышка)")
                i2.image(f"{base_avro}&type=template", caption="2. Старый снимок (до вспышки)")
                i3.image(f"{base_avro}&type=difference", caption="3. Разница (чистый сигнал)")
        except Exception:
            pass

if st.session_state.running:
    api = "https://api.alerce." + "online/ztf/v1/objects/"
    site = "https://alerce." + "online/object/"
    page = st.session_state.page_num
    status_box.info(f"🔄 Непрерывный перебор неба... Пакет №{page} | Проверено объектов: {len(st.session_state.seen_oids)} (нажми «⏹ Остановить поиск» для паузы)")

    try:
        url = f"{api}?classifier=lc_classifier&probability={min_conf/100.0}&ndet={min_ndet}&page={page}&page_size=25&order_by=lastmjd&order_mode=DESC"
        items = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).json().get("items", [])

        if not items:
            status_box.info("🔄 Дошли до конца списка — начинаю новый круг с 1-й страницы через 5 сек...")
            st.session_state.page_num = 1
            time.sleep(5)
            st.rerun()
        else:
            beep_now = False
            for obj in items:
                oid = obj.get("oid", "")
                if not oid.startswith("ZTF26") or oid in st.session_state.seen_oids:
                    continue
                st.session_state.seen_oids.add(oid)

                raw_cls = obj.get("class", "")
                if raw_cls in ("AGN", "QSO", "Blazar", "Periodic", "RRL", "CEP", "E"):
                    continue

                ra = round(float(obj.get("meanra", 0)), 5)
                dec = round(float(obj.get("meandec", 0)), 5)
                ndet = int(obj.get("ndet", 0))
                conf = round(float(obj.get("probability", 0)) * 100, 1)
                cls_name = CLASSES.get(raw_cls, raw_cls)

                is_free = False
                try:
                    xm = requests.get(f"{api}{oid}/xmatch", timeout=4).json()
                    if isinstance(xm, list) and len(xm) == 0:
                        is_free = True
                except Exception:
                    pass

                if conf >= 75.0 and is_free and 4 <= ndet <= 18:
                    status_label = "🔥 СУПЕР КАНДИДАТ (Свободен в базах!)"
                    beep_now = True
                elif conf >= 70.0:
                    status_label = "✅ Сильный кандидат"
                else:
                    status_label = "🟡 Кандидат"

                row_data = {
                    "Статус": status_label,
                    "Тип": cls_name,
                    "Уверенность": f"{conf}%",
                    "ID": oid,
                    "RA": ra,
                    "DEC": dec,
                    "Замеров": ndet,
                    "ALeRCE": f"{site}{oid}",
                    "TNS": "https://www.wis-tns." + f"org/search?ra={ra}&decl={dec}&radius=5&coords_unit=arcsec"
                }
                st.session_state.found_list.insert(0, row_data)
                if "СУПЕР КАНДИДАТ" in status_label:
                    st.session_state.last_super = row_data

            render_table()
            st.session_state.page_num += 1

            if beep_now:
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

            time.sleep(1.5)
            st.rerun()

    except Exception:
        status_box.warning("⏳ Сервер телескопа задумался — повторяю запрос через 3 секунды...")
        time.sleep(3)
        st.rerun()

