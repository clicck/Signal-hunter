import streamlit as st
import pandas as pd
import requests

st.set_page_config(page_title="Timur Gurov — Детектор сигналов", layout="wide")
st.title("🛰️   Частный детектор космических сигналов — Timur Gurov")
st.write("Прямой потоковый отбор свежих кандидатов с телескопа ZTF (чёрные дыры, сверхновые, двойные системы и аномалии) без скачивания файлов.")

mode = st.selectbox(
    "Что ищем в свежем потоке неба:",
    [
        "Все самые свежие космические аномалии (прямой поток алертов ZTF)",
        "Кандидаты в чёрные дыры / микролинзирование (порог от 10%)",
        "Мощные новые вспышки / сверхновые (SN)",
        "Тесные двойные и периодические системы (Periodic)"
    ]
)

min_prob = st.slider("Порог чувствительности детектора (%)", 10, 95, 25)
limit = st.slider("Сколько объектов выгрузить за один проход", 10, 50, 25)

if st.button("🚀   Запустить поиск свежих сигналов"):
    with st.spinner("Сканирую свежие пакеты телескопа ZTF..."):
        try:
            api_base = "https://api.alerce." + "online/ztf/v1/objects/"
            site_base = "https://alerce." + "online/object/"

            if "Все самые свежие" in mode:
                url = f"{api_base}?page_size={limit}&order_by=firstmjd&order_mode=DESC"
            else:
                class_map = {
                    "Кандидаты в чёрные дыры / микролинзирование (порог от 10%)": "Microlensing",
                    "Мощные новые вспышки / сверхновые (SN)": "SN",
                    "Тесные двойные и периодические системы (Periodic)": "Periodic"
                }
                cls = class_map[mode]
                url = f"{api_base}?classifier=lc_classifier&class={cls}&probability={min_prob/100.0}&page_size={limit}&order_by=firstmjd&order_mode=DESC"

            headers = {"User-Agent": "Mozilla/5.0"}
            r = requests.get(url, headers=headers, timeout=15)
            data = r.json()
            items = data.get("items", []) if isinstance(data, dict) else data

            if items:
                rows = []
                for obj in items:
                    oid = obj.get("oid", "")
                    ra = round(float(obj.get("meanra", 0)), 5)
                    dec = round(float(obj.get("meandec", 0)), 5)
                    prob = obj.get("probability")
                    prob_str = f"{round(float(prob)*100, 1)}%" if prob is not None else "Сырой сигнал"
                    ndet = obj.get("ndet", 0)
                    rows.append({
                        "ID сигнала": oid,
                        "Координата RA": ra,
                        "Координата DEC": dec,
                        "Уверенность": prob_str,
                        "Замеров": ndet,
                        "Проверка новизны": f"{site_base}{oid}"
                    })

                df = pd.DataFrame(rows)
                st.success(f"Поймано свежих сигналов: {len(df)} шт.!")
                st.dataframe(
                    df,
                    column_config={
                        "Проверка новизны": st.column_config.LinkColumn("Открыть карточку")
                    },
                    use_container_width=True
                )
            else:
                st.warning("По этому фильтру сейчас пусто — выбери первый пункт «Все самые свежие космические аномалии» и нажми поиск.")
        except Exception as e:
            st.error(f"Ошибка связи с сервером: {e}")
