import pickle
import pandas as pd
from pathlib import Path

import streamlit as st

st.title("предсказание цены автомобиля")

model_path = Path(__file__).with_name("model.pickle")

with model_path.open("rb") as file:
    model = pickle.load(file)

uploaded = st.file_uploader("загрузи csv с признаками машин", type="csv")

if uploaded is not None:
    cars = pd.read_csv(uploaded)
    for i, price in enumerate(model.predict(cars), start=1):
        st.write(f"машина {i}: {price:.0f}")


st.header("анализ ")
st.image(model_path.with_name("median_price.png"))
st.image(model_path.with_name("correlations.png"))

st.header("веса Ridge")
st.image(model_path.with_name("ridge_weights.png"))