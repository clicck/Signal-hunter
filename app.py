import time
from datetime import datetime, timezone, timedelta
import smtplib
from email.mime.text import MIMEText
import numpy as np
import requests
import streamlit as st
import pandas as pd

st.set_page_config(page_title="Timur Gurov — ЦУП ZTF + Нейроанализ", page_icon="🛰️", layout="wide")

st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at top right, #0f2035, #05080f 85%);
        color: #f0f4f8;
    }
    div[data-testid="stMetric"] {
        background: rgba(16, 34, 58, 0.85);
        border: 1px solid #264b77;
        padding: 14px 18px;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.45);
    }
    div.stButton > button {
        background-color: #162a45;
        color: #e2e8f0;
        border: 1px solid #2c5282;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.55rem 1rem;
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        background-color: #1e3a5f;
        border-color: #38bdf8;
        color: #ffffff;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(56, 189, 248, 0.25);
    }
    div.stButton > button[kind="primary"] {
        background-color: #b91c1c;
        border-color: #ef4444;
        color: #ffffff;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #dc2626;
        box-shadow: 0 4px 14px rgba(239, 68, 68, 0.4);
    }
</style>
""", unsafe_allow_html=True)

palomar_now = datetime.now(timezone.utc) - timedelta(hours=8)
palomar_hour = palomar_now.hour
is_palomar_night = (palomar_hour >= 18 or palomar_hour < 6)
obs_status = "🌙 НОЧЬ В США (Идёт живая съёмка неба!)" if is_palomar_night else "☀️ ДЕНЬ В США (Телескоп закрыт, идёт просмотр архива)"

st.title("🛰️ Мультиволновый Центр Управления ZTF — Timur Gurov")
st.caption(f"Обсерватория Паломар (США): {palomar_now.strftime('%H:%M')} местн. • {obs_status}")

for k, v in [
    ("running", False),
    ("found_list", []),
    ("page_num", 1),
    ("seen_oids", set()),
    ("last_super", None),
    ("emailed_oids", set()),
    ("last_filter", ""),
    ("last_notice", "")
]:
    if k not in st.session_state:
        st.session_state[k] = v

m1, m2, m3, m4 = st.columns(4)
novelty_count = sum(1 for x in st.session_state.found_list if "ПРОВЕРКА НА НОВИЗНУ" in x.get("Статус", ""))
m1.metric("📡 Статус радара", "АКТИВЕН" if st.session_state.running else "ПАУЗА")
m2.metric("🔎 Проверено сигналов", len(st.session_state.seen_oids))
m3.metric("📋 В таблице находок", len(st.session_state.found_list))
m4.metric("🟢 Требуют проверки", novelty_count)

st.divider()

with st.sidebar:
    st.header("⚙️ Фильтры точности")
    min_conf = st.slider("Порог уверенности (%)", 10, 95, 35)
    min_ndet = st.slider("Минимум ночных замеров", 3, 20, 4)
    max_duration = st.slider("Макс. длительность вспышки (для сверхновых, дн.)", 15, 250, 120)

    st.divider()
    st.subheader("📧 Уведомления на почту")
    email_to = st.text_input("Ваш Gmail для алертов:", placeholder="name@gmail.com")
    st.caption("Письма приходят при поимке 🟢 ТРЕБУЕТСЯ ПРОВЕРКА НА НОВИЗНУ.")

    st.divider()
    if st.button("🔔 Проверить звук браузера", use_container_width=True):
        st.components.v1.html(
            """<script>
            var c = new (window.AudioContext || window.webkitAudioContext)();
            var o = c.createOscillator();
            o.type = 'triangle'; o.frequency.setValueAtTime(880, c.currentTime);
            o.connect(c.destination); o.start(); o.stop(c.currentTime + 0.35);
            </script>""",
            height=0
        )
        st.toast("Звуковой модуль активен!")

ctrl_mode, ctrl_start, ctrl_stop, ctrl_clear = st.columns([2.2, 1.3, 0.9, 0.9])

with ctrl_mode:
    target_filter = st.selectbox(
        "Режим поиска:",
        [
            "💥 Взрывные транзиенты (Сверхновые / Новые)",
            "🕳️ Гравитационные линзы / кандидаты в ЧД (Microlensing)",
            "🌀 Пульсирующие / периодические системы",
            "⚡ Катаклизмические двойные с белым карликом / НЗ (CV/Nova)",
            "🔥 Только сверхновые типа Ia (SNIa)"
        ],
        label_visibility="collapsed"
    )
    if target_filter != st.session_state.last_filter:
        st.session_state.last_filter = target_filter
        st.session_state.page_num = 1
        st.session_state.last_notice = ""

with ctrl_start:
    if st.button("▶️ ЗАПУСТИТЬ ПОИСК", type="primary", use_container_width=True):
        st.session_state.running = True
        st.session_state.last_notice = ""
        st.rerun()
with ctrl_stop:
    if st.button("⏹ ПАУЗА", use_container_width=True):
        st.session_state.running = False
        st.rerun()
with ctrl_clear:
    if st.button("🗑 ОЧИСТИТЬ", use_container_width=True):
        st.session_state.found_list, st.session_state.seen_oids, st.session_state.page_num, st.session_state.last_super, st.session_state.last_notice = [], set(), 1, None, ""
        st.rerun()

status_box = st.empty()
if st.session_state.last_notice and not st.session_state.running:
    status_box.warning(st.session_state.last_notice)

CLASSES_DESC = {
    "SN": "💥 Сверхновая (взрыв звезды)",
    "SNIa": "💥 Сверхновая типа Ia (взрыв белого карлика)",
    "SNII": "💥 Сверхновая типа II (коллапс ядра в НЗ / ЧД)",
    "SNIbc": "💥 Сверхновая типа Ib/c (взрыв массивной звезды)",
    "SLSN": "🔥 Сверхъяркая сверхновая (рождение магнетара)",
    "CV/Nova": "⚡ Новая / Катаклизмическая двойная",
    "Microlensing": "🕳️ Гравитационное микролинзирование (кандидат в ЧД / линзу)",
    "Periodic": "🌀 Периодическая / пульсирующая система",
    "RRL": "💫 Пульсирующая звезда RR Лиры",
    "CEP": "💫 Цефеида",
    "E": "🌗 Затменная двойная система"
}

def analyze_lens_shape(mags):
    if len(mags) < 6:
        return "⏳ Мало точек для анализа формы", 0.0
    arr = np.array(mags, dtype=float)
    peak_idx = int(np.argmax(arr))
    peak_val = arr[peak_idx]
    base_val = np.median(arr)
    amp = peak_val - base_val

    if amp < 0.35:
        return "⚠️ Слабая амплитуда (шум / пятнистая звезда)", 15.0

    if peak_idx < 2 or peak_idx > len(arr) - 3:
        return "📈 Неполный профиль (только подъём или спад)", 35.0

    left = arr[:peak_idx]
    right = arr[peak_idx + 1:]

    left_mean = np.mean(left)
    right_mean = np.mean(right)
    sym_diff = abs(left_mean - right_mean) / (amp + 1e-5)

    secondary_peaks = np.sum(arr > (base_val + 0.75 * amp))
    if secondary_peaks > max(4, len(arr) * 0.25):
        return "🔄 Повторяющиеся вспышки (переменная звезда)", 20.0

    score = max(0.0, min(98.0, round((1.0 - sym_diff) * 100.0, 1)))
    if score >= 68.0:
        return f"🕳️ Симметричный колокол линзы ({score}%)", score
    return f"⚠️ Асимметричная вспышка / звезда ({score}%)", score

def check_novelty_catalogs(oid, ra, dec):
    """
    Проверяет, не записан ли объект как известная переменная звезда (VSX) или уже оформленный транзиент (TNS).
    Привязку к обычным галактикам (SDSS/PanSTARRS/AllWISE) пропускает — сверхновые вспыхивают внутри галактик.
    """
    host_note = ""
    try:
        xm = requests.get("https://api.alerce." + f"online/ztf/v1/objects/{oid}/xmatch", timeout=4).json()
        if isinstance(xm, list) and len(xm) > 0:
            for item in xm:
                cat_id = str(item.get("catid", "")).lower()
                if "tns" in cat_id:
                    return False, "📚 Уже зарегистрирован в TNS"
                if "vsx" in cat_id or "aavso" in cat_id:
                    return False, "📚 Есть в каталоге звёзд VSX"
            host_note = f" (галактика {xm[0].get('catid', '')})"
    except Exception:
        pass

    try:
        vsx_url = "https://cds.unistra." + f"fr/viz-bin/asu-tsv?-source=B/vsx/vsx&-c={ra}+{dec}&-c.rs=10&-out=Name,Type"
        vsx_txt = requests.get(vsx_url, timeout=4).text
        if vsx_txt and "<html" not in vsx_txt.lower():
            lines = [l.strip() for l in vsx_txt.splitlines() if l.strip() and not l.startswith(("#", "-", "_"))]
            if len(lines) > 2:
                return False, "📚 Есть в каталоге звёзд VSX"
    except Exception:
        pass

    return True, f"✨ Нет в VSX/TNS{host_note}"

def send_email_alert(to_addr, obj_info):
    if not to_addr or "@" not in to_addr:
        return
    try:
        sender = st.secrets.get("EMAIL_USER", "")
        pwd = st.secrets.get("EMAIL_PASS", "")
        if not sender or not pwd:
            return
        body = (
            f"Требуется проверка на новизну!\n\n"
            f"ID: {obj_info['ID']}\n"
            f"Природа: {obj_info['Что это']}\n"
            f"Длительность: {obj_info['Длительность (дн.)']} дн.\n"
            f"Анализ кривой: {obj_info['Анализ кривой']}\n"
            f"Каталоги: {obj_info['Базы VSX / ALeRCE']}\n"
            f"Координаты: RA={obj_info['RA']}, DEC={obj_info['DEC']}\n"
            f"Карточка: {obj_info['ALeRCE']}\n"
            f"Реестр TNS: {obj_info['TNS']}\n"
        )
        msg = MIMEText(body, "plain", "utf-8")
        msg["Subject"] = f"🟢 ПРОВЕРКА НА НОВИЗНУ: {obj_info['ID']} ({obj_info['Уверенность']})"
        msg["From"] = sender
        msg["To"] = to_addr
        with smtplib.SMTP_SSL("smtp.gmail." + "com", 465, timeout=8) as server:
            server.login(sender, pwd)
            server.send_message(msg)
    except Exception:
        pass

def highlight_super(row):
    if "ПРОВЕРКА НА НОВИЗНУ" in str(row.get("Статус", "")):
        return ["background-color: #14532d; color: #ffffff; font-weight: bold"] * len(row)
    return [""] * len(row)

tab_radar, tab_snaps, tab_sound = st.tabs([
    "📡 Радар и Нейро-фильтр новизны",
    "📸 Снимки телескопа и Бланк TNS",
    "🔊 Сонификация и Архив CSV"
])

with tab_radar:
    table_box = st.empty()
    if st.session_state.found_list:
        df = pd.DataFrame(st.session_state.found_list)
        display_cols = ["Статус", "Что это", "Длительность (дн.)", "Анализ кривой", "Базы VSX / ALeRCE", "Уверенность", "Кривая блеска", "ID", "RA", "DEC", "Замеров", "ALeRCE", "TNS"]
        styled = df[display_cols].style.apply(highlight_super, axis=1)
        table_box.dataframe(
            styled,
            column_config={
                "Кривая блеска": st.column_config.LineChartColumn("График блеска", y_min=0, y_max=8),
                "ALeRCE": st.column_config.LinkColumn("Карточка"),
                "TNS": st.column_config.LinkColumn("Поиск в TNS")
            },
            use_container_width=True,
            height=420
        )
    else:
        table_box.info("Выберите режим вверху и нажмите «▶️ ЗАПУСТИТЬ ПОИСК».")

with tab_snaps:
    if st.session_state.found_list:
        snap_ids = [f"{item['ID']} — {item['Что это']} ({item['Статус']})" for item in st.session_state.found_list]
        chosen_snap_label = st.selectbox("Выберите любой найденный объект для просмотра снимков с телескопа ZTF:", snap_ids)
        chosen_snap_id = chosen_snap_label.split(" — ")[0]
        s_obj = next((x for x in st.session_state.found_list if x["ID"] == chosen_snap_id), st.session_state.found_list[0])

        st.subheader(f"Анализ кадра: {s_obj['ID']} — {s_obj['Что это']} ({s_obj['Уверенность']})")
        st.write(f"**Длительность события:** {s_obj.get('Длительность (дн.)', '-')} дн. • **Анализ кривой:** {s_obj.get('Анализ кривой', '-')} • **Базы:** {s_obj.get('Базы VSX / ALeRCE', '-')}")
        col_pics, col_tns = st.columns([2, 1])
        with col_pics:
            if s_obj.get("candid"):
                i1, i2, i3 = st.columns(3)
                base_avro = "https://avro.alerce." + f"online/get_stamp?oid={s_obj['ID']}&candid={s_obj['candid']}&format=png"
                i1.image(f"{base_avro}&type=science", caption="1. Новый снимок (вспышка)")
                i2.image(f"{base_avro}&type=template", caption="2. Старый снимок (до вспышки)")
                i3.image(f"{base_avro}&type=difference", caption="3. Разница (чистый сигнал)")
            else:
                st.warning("Для этого объекта кадры ещё обрабатываются сервером.")
        with col_tns:
            st.markdown("**📋 Готовый бланк для подачи в TNS:**")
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
    else:
        st.info("Снимки телескопа и готовый бланк TNS появятся здесь сразу после первой находки.")

with tab_sound:
    st.subheader("🔊 Физическая сонификация реальных замеров яркости")
    st.caption("Преобразует реальные ночные замеры блеска выбранного объекта в звуковую волну с учётом его профиля.")
    if st.session_state.found_list:
        obj_ids = [f"{item['ID']} — {item['Что это']} ({item['Уверенность']})" for item in st.session_state.found_list]
        selected_label = st.selectbox("Выберите пойманный объект для озвучки:", obj_ids)
        selected_id = selected_label.split(" — ")[0]
        selected_obj = next((x for x in st.session_state.found_list if x["ID"] == selected_id), None)

        if selected_obj and selected_obj.get("Кривая блеска"):
            mags_arr = selected_obj["Кривая блеска"]
            raw_type = selected_obj.get("raw_cls", "SN")
            if st.button("🎵 Проиграть звук выбранного сигнала", type="primary"):
                if raw_type == "Microlensing":
                    mode_js = "bh"
                    sound_desc = "🕳️ Профиль гравитационной линзы / ЧД: нарастающий низкочастотный чирп по пику яркости."
                elif raw_type in ("Periodic", "RRL", "CEP", "E", "CV/Nova"):
                    mode_js = "pulsar"
                    sound_desc = "🌀 Профиль пульсирующей / компактной системы: ритмичная дробь импульсов."
                else:
                    mode_js = "sn"
                    sound_desc = "💥 Профиль сверхновой: ударная волна вспышки и эхо затухания."

                st.components.v1.html(
                    f"""<script>
                    (function() {{
                        var vals = {mags_arr};
                        var mode = "{mode_js}";
                        if (!vals || vals.length === 0) return;
                        var ctx = new (window.AudioContext || window.webkitAudioContext)();
                        var minV = Math.min.apply(null, vals);
                        var maxV = Math.max.apply(null, vals);
                        var span = (maxV - minV) || 1;
                        var now = ctx.currentTime;

                        if (mode === "bh") {{
                            var osc = ctx.createOscillator();
                            var gain = ctx.createGain();
                            osc.type = 'sawtooth';
                            var startFreq = Math.max(55, 110 - maxV * 6);
                            osc.frequency.setValueAtTime(startFreq, now);
                            osc.frequency.exponentialRampToValueAtTime(startFreq * 4.5, now + 2.2);
                            gain.gain.setValueAtTime(0.05, now);
                            gain.gain.linearRampToValueAtTime(0.35, now + 1.8);
                            gain.gain.exponentialRampToValueAtTime(0.001, now + 2.4);
                            osc.connect(gain); gain.connect(ctx.destination);
                            osc.start(now); osc.stop(now + 2.45);
                        }} else if (mode === "pulsar") {{
                            var step = 0.09;
                            for (var i = 0; i < 28; i++) {{
                                var v = vals[i % vals.length];
                                var norm = (v - minV) / span;
                                var t = now + i * (step - norm * 0.04);
                                var osc = ctx.createOscillator();
                                var gain = ctx.createGain();
                                osc.type = 'square';
                                osc.frequency.setValueAtTime(140 + norm * 220, t);
                                gain.gain.setValueAtTime(0.25, t);
                                gain.gain.exponentialRampToValueAtTime(0.001, t + 0.035);
                                osc.connect(gain); gain.connect(ctx.destination);
                                osc.start(t); osc.stop(t + 0.04);
                            }}
                        }} else {{
                            vals.forEach(function(v, idx) {{
                                var norm = (v - minV) / span;
                                var t = now + idx * 0.16;
                                var osc = ctx.createOscillator();
                                var gain = ctx.createGain();
                                osc.type = 'triangle';
                                osc.frequency.setValueAtTime(90 + norm * 380, t);
                                gain.gain.setValueAtTime(0.3, t);
                                gain.gain.exponentialRampToValueAtTime(0.001, t + 0.25);
                                osc.connect(gain); gain.connect(ctx.destination);
                                osc.start(t); osc.stop(t + 0.26);
                            }});
                        }}
                    }})();
                    </script>""",
                    height=0
                )
                st.success(f"{sound_desc} ({len(mags_arr)} замеров объекта **{selected_id}**)")
        else:
            st.warning("У этого объекта недостаточно точек блеска для озвучки.")

        st.divider()
        st.subheader("💾 Экспорт журнала находок")
        export_df = pd.DataFrame(st.session_state.found_list).drop(columns=["Кривая блеска", "candid", "firstmjd", "first_mag", "filter", "raw_cls"], errors="ignore")
        csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="📥 Скачать таблицу кандидатов в Excel / CSV",
            data=csv_bytes,
            file_name="Timur_Gurov_ZTF_Novelty_Analysis.csv",
            mime="text/csv"
        )
    else:
        st.info("Сначала поймайте хотя бы один сигнал на первой вкладке.")

if st.session_state.running:
    api = "https://api.alerce." + "online/ztf/v1/objects/"
    site = "https://alerce." + "online/object/"
    page = st.session_state.page_num
    status_box.info(f"🔄 Радар сканирует пакет №{page} ({target_filter})...")

    try:
        # Для архивных классов (Microlensing, Periodic, CV/Nova) убираем order_by=firstmjd, чтобы не получать пустой список
        if "Microlensing" in target_filter:
            url = f"{api}?classifier=lc_classifier&class=Microlensing&probability=0.05&ndet={min_ndet}&page={page}&page_size=15"
        elif "Пульсирующие" in target_filter:
            url = f"{api}?classifier=lc_classifier&class=Periodic&probability={min_conf/100.0}&ndet={min_ndet}&page={page}&page_size=15"
        elif "CV/Nova" in target_filter:
            url = f"{api}?classifier=lc_classifier&class=CV/Nova&probability={min_conf/100.0}&ndet={min_ndet}&page={page}&page_size=15"
        elif "SNIa" in target_filter:
            url = f"{api}?classifier=lc_classifier&class=SNIa&probability={min_conf/100.0}&ndet={min_ndet}&page={page}&page_size=15&order_by=firstmjd&order_mode=DESC"
        else:
            url = f"{api}?classifier=lc_classifier&probability={min_conf/100.0}&ndet={min_ndet}&page={page}&page_size=15&order_by=firstmjd&order_mode=DESC"

        items = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).json().get("items", [])

        if not items:
            st.session_state.running = False
            st.session_state.last_notice = "ℹ️ По выбранному фильтру новых записей на этой странице нет. Смените режим или нажмите «🗑 ОЧИСТИТЬ»."
            st.rerun()
        else:
            beep_now = False
            for obj in items:
                oid = obj.get("oid", "")
                if oid in st.session_state.seen_oids:
                    continue
                st.session_state.seen_oids.add(oid)

                firstmjd = float(obj.get("firstmjd", 0))
                lastmjd = float(obj.get("lastmjd", 0))
                duration_days = round(max(0.0, lastmjd - firstmjd), 1)

                # Барьер длительности применяем только к взрывным транзиентам и сверхновым
                is_archive_mode = any(k in target_filter for k in ["Microlensing", "Пульсирующие", "CV/Nova"])
                if not is_archive_mode and duration_days > max_duration:
                    continue

                ndet = int(obj.get("ndet", 0))
                raw_cls = obj.get("class", "")
                if "Взрывные" in target_filter and raw_cls in ("AGN", "QSO", "Blazar", "YSO", "Periodic", "RRL", "CEP", "E"):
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
                conf = round(float(obj.get("probability", 0)) * 100, 1)
                cls_name = CLASSES_DESC.get(raw_cls, f"Редкий транзиент ({raw_cls})")

                lens_verdict, lens_score = analyze_lens_shape(mags)
                is_novel, db_status = check_novelty_catalogs(oid, ra, dec)

                if is_novel and (conf >= 60.0 or lens_score >= 75.0) and duration_days <= 120.0:
                    status_label = "🟢 ТРЕБУЕТСЯ ПРОВЕРКА НА НОВИЗНУ"
                    beep_now = True
                elif raw_cls == "Microlensing" and lens_score >= 68.0:
                    status_label = "🕳️ СИЛЬНЫЙ ПРОФИЛЬ ЛИНЗЫ / ЧД"
                elif raw_cls == "Microlensing":
                    status_label = "⚠️ СЛАБЫЙ ПРОФИЛЬ (Похоже на звезду)"
                else:
                    status_label = "🟡 Кандидат"

                row_data = {
                    "Статус": status_label,
                    "Что это": cls_name,
                    "Длительность (дн.)": duration_days,
                    "Анализ кривой": lens_verdict,
                    "Базы VSX / ALeRCE": db_status,
                    "Уверенность": f"{conf}%",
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
                    "filter": flt,
                    "raw_cls": raw_cls
                }
                st.session_state.found_list.insert(0, row_data)

                if "ПРОВЕРКА НА НОВИЗНУ" in status_label:
                    st.session_state.last_super = row_data
                    if oid not in st.session_state.emailed_oids:
                        send_email_alert(email_to, row_data)
                        st.session_state.emailed_oids.add(oid)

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
