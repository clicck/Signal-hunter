import time
import smtplib
from email.mime.text import MIMEText
import requests
import streamlit as st
import pandas as pd

st.set_page_config(page_title="Timur Gurov — Пульт астрофизика ZTF", layout="wide")
st.title("🔭 Пульт детектора транзиентов ZTF (2026) — Timur Gurov")
st.caption("Анти-астероид фильтр, кривые блеска, расшифровка типа объекта, уведомления на почту, бланк TNS, архив находок и сонификация.")

for k, v in [
    ("running", False),
    ("found_list", []),
    ("page_num", 1),
    ("seen_oids", set()),
    ("last_super", None),
    ("emailed_oids", set())
]:
    if k not in st.session_state:
        st.session_state[k] = v

c1, c2, c3 = st.columns(3)
min_conf = c1.slider("Минимальная уверенность (%)", 30, 95, 50)
min_ndet = c2.slider("Минимум замеров (снимков)", 3, 15, 3)
max_age_days = c3.slider("Макс. возраст вспышки (дней)", 2, 60, 14)

email_to = st.text_input("📧 Почта для уведомлений о супер-кандидатах (оставь пустым, если не нужно):", value="")

b1, b2, b3 = st.columns(3)
if b1.button("▶️ Запустить автопоиск (до нажатия Паузы)", type="primary"):
    st.session_state.running = True
if b2.button("⏹ Остановить поиск"):
    st.session_state.running = False
if b3.button("🗑 Очистить текущую выдачу"):
    st.session_state.found_list, st.session_state.seen_oids, st.session_state.page_num, st.session_state.last_super = [], set(), 1, None

CLASSES_DESC = {
    "SN": "💥 Сверхновая (взрыв звезды)",
    "SNIa": "💥 Сверхновая типа Ia (термоядерный взрыв белого карлика)",
    "SNII": "💥 Сверхновая типа II (коллапс ядра в нейтронную звезду / ЧД)",
    "SNIbc": "💥 Сверхновая типа Ib/c (взрыв массивной звезды без водорода)",
    "SLSN": "🔥 Сверхъяркая сверхновая (возможное рождение магнетара)",
    "CV/Nova": "⚡ Новая / Катаклизмическая двойная (вспышка на белом карлике / НЗ)",
    "Microlensing": "🕳️ Гравитационное микролинзирование (кандидат в чёрную дыру / линзу)",
    "Periodic": "🌀 Периодическая переменная / пульсирующая система",
    "RRL": "💫 Пульсирующая звезда типа RR Лиры",
    "CEP": "💫 Цефеида (пульсирующий сверхгигант)",
    "E": "🌗 Затменная двойная система"
}

def send_email_alert(to_addr, obj_info):
    if not to_addr or "@" not in to_addr:
        return
    try:
        sender = st.secrets.get("EMAIL_USER", "")
        pwd = st.secrets.get("EMAIL_PASS", "")
        if not sender or not pwd:
            return
        body = (
            f"Пойман супер-кандидат на открытие!\n\n"
            f"ID: {obj_info['ID']}\n"
            f"Природа объекта: {obj_info['Что это']}\n"
            f"Уверенность: {obj_info['Уверенность']}\n"
            f"Возраст вспышки: {obj_info['Возраст (дн.)']} дн.\n"
            f"Координаты: RA={obj_info['RA']}, DEC={obj_info['DEC']}\n"
            f"Карточка: {obj_info['ALeRCE']}\n"
            f"Проверка TNS: {obj_info['TNS']}\n"
        )
        msg = MIMEText(body, "plain", "utf-8")
        msg["Subject"] = f"🔥 СУПЕР КАНДИДАТ ZTF: {obj_info['ID']} ({obj_info['Уверенность']})"
        msg["From"] = sender
        msg["To"] = to_addr
        with smtplib.SMTP_SSL("smtp.gmail." + "com", 465, timeout=8) as server:
            server.login(sender, pwd)
            server.send_message(msg)
    except Exception:
        pass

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
        display_cols = ["Статус", "Что это", "Уверенность", "Возраст (дн.)", "Кривая блеска", "ID", "RA", "DEC", "Замеров", "ALeRCE", "TNS"]
        df_view = df[display_cols]
        styled = df_view.style.apply(highlight_super, axis=1)
        table_box.dataframe(
            styled,
            column_config={
                "Кривая блеска": st.column_config.LineChartColumn("Яркость (график)", y_min=0, y_max=8),
                "ALeRCE": st.column_config.LinkColumn("Карточка"),
                "TNS": st.column_config.LinkColumn("Поиск в TNS")
            },
            use_container_width=True
        )

render_table()

if st.session_state.last_super:
    s_obj = st.session_state.last_super
    with super_box:
        st.success(f"🔥 ПОЙМАН СУПЕР КАНДИДАТ: {s_obj['ID']} — {s_obj['Что это']} ({s_obj['Уверенность']})")
        col_pics, col_tns = st.columns([2, 1])
        with col_pics:
            if s_obj.get("candid"):
                i1, i2, i3 = st.columns(3)
                base_avro = "https://avro.alerce." + f"online/get_stamp?oid={s_obj['ID']}&candid={s_obj['candid']}&format=png"
                i1.image(f"{base_avro}&type=science", caption="1. Новый снимок")
                i2.image(f"{base_avro}&type=template", caption="2. Старое небо")
                i3.image(f"{base_avro}&type=difference", caption="3. Разница (сигнал)")
        with col_tns:
            st.markdown("**📋 Черновик заявки для TNS (Timur Gurov):**")
            tns_draft = (
                f"Reporter: Timur Gurov\n"
                f"Internal Name: {s_obj['ID']}\n"
                f"RA (deg): {s_obj['RA']}\n"
                f"DEC (deg): {s_obj['DEC']}\n"
                f"Discovery Date (MJD): {s_obj.get('firstmjd', '-')}\n"
                f"Discovery Mag: {s_obj.get('first_mag', '-')} (Filter: {s_obj.get('filter', '-')})\n"
                f"Instrument: ZTF (Palomar 48-inch)\n"
                f"Suggested Type: {s_obj['Что это']}"
            )
            st.code(tns_draft, language="text")

if st.session_state.running:
    api = "https://api.alerce." + "online/ztf/v1/objects/"
    site = "https://alerce." + "online/object/"
    page = st.session_state.page_num
    status_box.info(f"🔄 Автопоиск активен... Пакет №{page} | Проверено объектов: {len(st.session_state.seen_oids)}")

    try:
        url = f"{api}?classifier=lc_classifier&probability={min_conf/100.0}&ndet={min_ndet}&page={page}&page_size=20&order_by=lastmjd&order_mode=DESC"
        items = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).json().get("items", [])

        if not items:
            status_box.info("🔄 Конец списка — начинаю новый круг с 1-й страницы через 5 сек...")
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
                if raw_cls in ("AGN", "QSO", "Blazar", "YSO"):
                    continue

                firstmjd = float(obj.get("firstmjd", 0))
                lastmjd = float(obj.get("lastmjd", 0))
                age_days = round(lastmjd - firstmjd, 1)
                if age_days > max_age_days:
                    continue

                dets = []
                try:
                    dets = requests.get(f"{api}{oid}/detections", timeout=5).json()
                except Exception:
                    pass

                mags, candid, first_mag, flt = [], None, "-", "-"
                if isinstance(dets, list) and dets:
                    ras = [float(d.get("ra", 0)) for d in dets if d.get("ra")]
                    decs = [float(d.get("dec", 0)) for d in dets if d.get("dec")]
                    if ras and decs and ((max(ras) - min(ras)) > 0.0006 or (max(decs) - min(decs)) > 0.0006):
                        continue
                    mags = [round(max(0.1, 22.0 - float(d.get("magpsf", 20.0))), 2) for d in dets if d.get("magpsf")]
                    candid = dets[-1].get("candid")
                    first_mag = round(float(dets[0].get("magpsf", 0)), 2)
                    flt = "g" if dets[0].get("fid") == 1 else "r"

                ra = round(float(obj.get("meanra", 0)), 5)
                dec = round(float(obj.get("meandec", 0)), 5)
                ndet = int(obj.get("ndet", 0))
                conf = round(float(obj.get("probability", 0)) * 100, 1)
                cls_name = CLASSES_DESC.get(raw_cls, f"Редкий транзиент ({raw_cls})")

                is_free = False
                try:
                    xm = requests.get(f"{api}{oid}/xmatch", timeout=4).json()
                    if isinstance(xm, list) and len(xm) == 0:
                        is_free = True
                except Exception:
                    pass

                if conf >= 75.0 and is_free and age_days <= 7.0:
                    status_label = "🔥 СУПЕР КАНДИДАТ (Свободен!)"
                    beep_now = True
                elif conf >= 70.0:
                    status_label = "✅ Сильный кандидат"
                else:
                    status_label = "🟡 Кандидат"

                row_data = {
                    "Статус": status_label,
                    "Что это": cls_name,
                    "Уверенность": f"{conf}%",
                    "Возраст (дн.)": age_days,
                    "Кривая блеска": mags,
                    "ID": oid,
                    "RA": ra,
                    "DEC": dec,
                    "Замеров": ndet,
                    "ALeRCE": f"{site}{oid}",
                    "TNS": "https://www.wis-tns." + f"org/search?ra={ra}&decl={dec}&radius=5&coords_unit=arcsec",
                    "candid": candid,
                    "firstmjd": round(firstmjd, 5),
                    "first_mag": first_mag,
                    "filter": flt
                }
                st.session_state.found_list.insert(0, row_data)

                if "СУПЕР КАНДИДАТ" in status_label:
                    st.session_state.last_super = row_data
                    if oid not in st.session_state.emailed_oids:
                        send_email_alert(email_to, row_data)
                        st.session_state.emailed_oids.add(oid)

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
        status_box.warning("⏳ Сервер телескопа задумался — повторяю через 3 секунды...")
        time.sleep(3)
        st.rerun()

st.divider()
st.subheader("🔊 Сонификация: послушать кривую блеска найденного объекта")
st.caption("Переводит реальные ночные замеры яркости выбранной звезды или вспышки в звук (чем ярче вспышка, тем выше тон).")

if st.session_state.found_list:
    obj_ids = [f"{item['ID']} — {item['Что это']} ({item['Уверенность']})" for item in st.session_state.found_list]
    selected_label = st.selectbox("Выбери пойманный объект из таблицы:", obj_ids)
    selected_id = selected_label.split(" — ")[0]
    selected_obj = next((x for x in st.session_state.found_list if x["ID"] == selected_id), None)

    if selected_obj and selected_obj.get("Кривая блеска"):
        mags_arr = selected_obj["Кривая блеска"]
        if st.button("🎵 Проиграть звук этого космического сигнала"):
            st.components.v1.html(
                f"""<script>
                (function() {{
                    var vals = {mags_arr};
                    if (!vals || vals.length === 0) return;
                    var ctx = new (window.AudioContext || window.webkitAudioContext)();
                    var minV = Math.min.apply(null, vals);
                    var maxV = Math.max.apply(null, vals);
                    var span = (maxV - minV) || 1;
                    vals.forEach(function(v, idx) {{
                        var osc = ctx.createOscillator();
                        var gain = ctx.createGain();
                        osc.type = 'sine';
                        var freq = 240 + ((v - minV) / span) * 860;
                        var tStart = ctx.currentTime + idx * 0.22;
                        osc.frequency.setValueAtTime(freq, tStart);
                        gain.gain.setValueAtTime(0.25, tStart);
                        gain.gain.exponentialRampToValueAtTime(0.001, tStart + 0.20);
                        osc.connect(gain);
                        gain.connect(ctx.destination);
                        osc.start(tStart);
                        osc.stop(tStart + 0.21);
                    }});
                }})();
                </script>""",
                height=0
            )
            st.success(f"Воспроизвожу {len(mags_arr)} замеров яркости объекта **{selected_id}**!")
    else:
        st.warning("У этого объекта пока мало точек яркости для построения звуковой дорожки.")
else:
    st.info("Сначала поймай хотя бы один сигнал в таблицу выше — и здесь появится плеер для его озвучки.")

st.divider()
st.subheader("📜 Журнал истории находок — Timur Gurov")
if st.session_state.found_list:
    export_df = pd.DataFrame(st.session_state.found_list).drop(columns=["Кривая блеска", "candid", "firstmjd", "first_mag", "filter"], errors="ignore")
    csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="💾 Скачать всю историю кандидатов в Excel / CSV",
        data=csv_bytes,
        file_name="Timur_Gurov_ZTF_History.csv",
        mime="text/csv"
    )
else:
    st.info("История текущей сессии пока пуста — запусти автопоиск выше.")
