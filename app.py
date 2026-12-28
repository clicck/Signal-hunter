import streamlit as st
import pandas as pd
from alerce.core import Alerce

st.set_page_config(page_title="Timur Gurov — Детектор сигналов", layout="wide")
st.title("🛰️ Частный детектор космических сигналов — Timur Gurov")
st.write("Прямой поиск аномалий в свежих данных телескопа ZTF (кандидаты в чёрные дыры, двойные системы и вспышки) без скачивания файлов.")

target_class = st.selectbox(
    "Какой тип сигналов отбирать из потока:",
    [
        "Microlensing (Кандидаты в блуждающие чёрные дыры / линзирование)",
        "SN (Новые мощные вспышки / сверхновые)",
        "Periodic (Тесные двойные и пульсирующие системы)"
    ]
)

min_prob = st.slider("Минимальная вероятность чистого сигнала (%)", 50, 99, 75)

if st.button("🚀 Запустить поиск свежих сигналов"):
    with st.spinner("Сканирую поток телескопа и отсеиваю шум..."):
        class_map = {
            "Microlensing (Кандидаты в блуждающие чёрные дыры / линзирование)": "Microlensing",
            "SN (Новые мощные вспышки / сверхновые)": "SN",
            "Periodic (Тесные двойные и пульсирующие системы)": "Periodic"
        }
        selected = class_map[target_class]
        try:
            client = Alerce()
            df = client.query_objects(
                survey="ztf",
                classifier="lc_classifier",
                class_name=selected,
                probability=min_prob / 100.0,
                page_size=25,
                order_by="firstmjd",
                order_mode="DESC",
                format="pandas"
            )
            if df is not None and not df.empty:
                clean_df = df[["oid", "meanra", "meandec", "probability", "ndet"]].copy()
                clean_df.columns = ["ID объекта", "Координата RA", "Координата DEC", "Вероятность сигнала", "Кол-во замеров"]
                clean_df["Вероятность сигнала"] = (clean_df["Вероятность сигнала"] * 100).round(1).astype(str) + "%"
                st.success(f"Отобрано свежих кандидатов: {len(clean_df)} шт.")
                st.dataframe(clean_df, use_container_width=True)
            else:
                st.warning("Свежих сигналов выше выбранного порога сейчас нет — попробуй сдвинуть ползунок вероятности чуть ниже.")
        except Exception as e:
            st.error(f"Ошибка при опросе потока телескопа: {e}")
