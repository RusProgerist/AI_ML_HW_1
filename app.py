import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Оценка стоимости автомобилей", layout="wide")
BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_artifacts():
    with (BASE_DIR / "car_price_model.pickle").open("rb") as file:
        return pickle.load(file)


def split_torque(value):
    if pd.isna(value):
        return np.nan, np.nan
    text = str(value).lower().replace(",", "")
    text = text.replace(" at ", "@").replace("+/-", "+").replace("/", "@")
    parts = text.split("@", 1)
    torque = parts[0].split("(")[0]
    torque = float(torque.replace("nm", "").replace("kgm", ""))
    if "kgm" in text and "nm" not in text:
        torque *= 9.81
    rpm = np.nan
    if len(parts) > 1:
        rpm_text = parts[1].split("(")[0]
        rpm_text = rpm_text.replace("rpm", "").replace("~", "-")
        if "+" in rpm_text:
            rpm = sum(float(x) for x in rpm_text.split("+"))
        else:
            rpm = max(float(x) for x in rpm_text.split("-"))
    return torque, rpm


def prepare_features(raw_df, artifacts):
    data = raw_df.copy().drop(columns=["selling_price"], errors="ignore")
    full_name = data["name"].astype("string")
    data["name"] = full_name.str.split().str[0]

    for col in ["mileage", "engine", "max_power"]:
        data[col] = pd.to_numeric(
            data[col].astype("string").str.split().str[0], errors="coerce"
        )
    for col in ["year", "km_driven", "seats"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    if "max_torque_rpm" not in data.columns:
        parsed = [split_torque(v) for v in data["torque"]]
        data[["torque", "max_torque_rpm"]] = pd.DataFrame(parsed, index=data.index)
    else:
        for col in ["torque", "max_torque_rpm"]:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    medians = artifacts["medians"]
    for col, median in medians.items():
        data[col] = data[col].fillna(median)
    data["engine"] = data["engine"].astype(int)
    data["seats"] = data["seats"].astype(int)

    data["year_squared"] = (data["year"] - 2000) ** 2
    data["power_per_litre"] = data["max_power"] / (data["engine"] / 1000)
    data["log_km"] = np.log1p(data["km_driven"])
    car_model = full_name.str.split().str[:2].str.join(" ")
    encoder = artifacts["model"].named_steps["preprocessor"].named_transformers_["cat"]
    model_idx = artifacts["categorical_columns"].index("car_model")
    known_models = encoder.categories_[model_idx]
    data["car_model"] = car_model.where(car_model.isin(known_models), "other")

    return data[artifacts["feature_columns"]].copy()


st.title("Предсказание стоимости автомобилей")
st.caption("Ridge + Feature Engineering")

artifacts = load_artifacts()

eda_tab, prediction_tab, weights_tab = st.tabs([
    "Анализ данных", "Предсказание цены", "Коэффициенты"
])

with eda_tab:
    st.subheader("Анализ данных")
    eda_path = BASE_DIR / "eda_train.csv"
    df = pd.read_csv(eda_path)
    st.metric("Число автомобилей", f"{len(df):,}".replace(",", " "))
    st.write("Распределение цен")
    counts, edges = np.histogram(df["selling_price"].dropna(), bins=30)
    centers = (edges[:-1] + edges[1:]) / 2
    st.bar_chart(pd.DataFrame({"Количество": counts}, index=centers))
    st.write("Год и цена")
    st.scatter_chart(df, x="year", y="selling_price")
    st.write("Медианная цена по топливу")
    st.bar_chart(df.groupby("fuel")["selling_price"].median().sort_values())
    with st.expander("Данные"):
        st.dataframe(df.head(100), use_container_width=True)

with prediction_tab:
    manual_tab, csv_tab = st.tabs(["Ручной ввод", "Загрузка CSV"])

    with manual_tab:
        encoder = artifacts["model"].named_steps["preprocessor"].named_transformers_["cat"]
        cat_cols = artifacts["categorical_columns"]

        def categories(column):
            return list(encoder.categories_[cat_cols.index(column)])

        with st.form("car_form"):
            name = st.text_input("Марка и модель", value="Maruti Swift")
            col1, col2 = st.columns(2)
            with col1:
                year = st.number_input("Год выпуска", min_value=1950, max_value=2030, value=2018)
                km_driven = st.number_input("Пробег, км", min_value=0, value=50000, step=1000)
                mileage = st.number_input("Расход авто, kmpl", min_value=0.0, value=20.0, step=0.1)
                engine = st.number_input("Объём двигателя, см куб.", min_value=1, value=1200)
                max_power = st.number_input("Мощность, bhp", min_value=0.0, value=80.0, step=1.0)
                seats = st.selectbox("Количество мест", categories("seats"))
            with col2:
                fuel = st.selectbox("Топливо", categories("fuel"))
                seller_type = st.selectbox("Продавец", categories("seller_type"))
                transmission = st.selectbox("Коробка передач", categories("transmission"))
                owner = st.selectbox("Владелец", categories("owner"))
                torque = st.number_input("Крутящий момент, Nm", min_value=0.0, value=190.0)
                max_torque_rpm = st.number_input("Обороты при макс. моменте, rpm", min_value=0, value=2000, step=100)

            submitted = st.form_submit_button("Предсказать цену")

        if submitted:
            raw_car = pd.DataFrame([{
                "name": name,
                "year": year,
                "km_driven": km_driven,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "seats": seats,
                "torque": torque,
                "max_torque_rpm": max_torque_rpm,
            }])
            features = prepare_features(raw_car, artifacts)
            price = artifacts["model"].predict(features)[0]
            st.metric("Предсказанная цена", f"{price:,.0f}")

    with csv_tab:
        st.write("Загрузите CSV в формате исходного датасета.")
        file = st.file_uploader("CSV-файл", type=["csv"])
        if file is not None:
            raw_df = pd.read_csv(file)
            features = prepare_features(raw_df, artifacts)
            predictions = artifacts["model"].predict(features)
            result = raw_df.copy()
            result["predicted_price"] = predictions
            st.success(f"Готово: {len(result)} строк")
            st.dataframe(result, use_container_width=True)
            st.download_button(
                "Скачать результат",
                data=result.to_csv(index=False).encode("utf-8-sig"),
                file_name="car_price_predictions.csv", mime="text/csv"
            )

with weights_tab:
    st.subheader("Коэффициенты модели")
    pipeline = artifacts["model"]
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    coefs = pipeline.named_steps["model"].coef_
    weights = pd.Series(coefs, index=names, name="Коэффициент")
    n = st.slider("Число признаков", 5, len(weights), min(20, len(weights))) if len(weights) >= 5 else len(weights)
    top = weights.reindex(weights.abs().sort_values(ascending=False).index).head(n)
    st.bar_chart(top.sort_values())
    st.dataframe(top.to_frame(), use_container_width=True)
