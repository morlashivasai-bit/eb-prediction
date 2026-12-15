from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "electricity_bill.csv"

st.set_page_config(page_title="Electricity Bill Predictor", page_icon="⚡", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def train_model():
    data = load_data()
    X = data[["Units"]]
    y = data["Bill"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "MSE": mean_squared_error(y_test, predictions),
        "R²": r2_score(y_test, predictions),
    }
    return model, metrics, data

st.title("⚡ Electricity Bill Prediction")
st.caption("Linear Regression model based on the data and workflow in your uploaded Colab notebook.")

model, metrics, data = train_model()

left, right = st.columns([1, 1])
with left:
    st.subheader("Predict your bill")
    units = st.number_input(
        "Electricity consumption (units / kWh)",
        min_value=0.0,
        max_value=100000.0,
        value=250.0,
        step=10.0,
    )
    if st.button("Predict bill", type="primary", use_container_width=True):
        predicted_bill = float(model.predict(pd.DataFrame({"Units": [units]}))[0])
        st.metric("Estimated electricity bill", f"₹{predicted_bill:,.2f}")
        st.caption("This is a model estimate, not an official utility tariff calculation.")

with right:
    st.subheader("Model evaluation")
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE", f"{metrics['MAE']:.2f}")
    m2.metric("MSE", f"{metrics['MSE']:.2f}")
    m3.metric("R²", f"{metrics['R²']:.3f}")

st.divider()
st.subheader("Training dataset")
st.dataframe(data, use_container_width=True, hide_index=True)

st.subheader("Units vs. bill")
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(data["Units"], data["Bill"], label="Notebook data")
line_x = pd.DataFrame({"Units": sorted(data["Units"].tolist())})
ax.plot(line_x["Units"], model.predict(line_x), label="Linear Regression", linewidth=2)
ax.set_xlabel("Units")
ax.set_ylabel("Bill (₹)")
ax.grid(alpha=0.25)
ax.legend()
st.pyplot(fig, use_container_width=True)
plt.close(fig)

with st.expander("About this model and its limitations"):
    st.write(
        "The notebook contains 20 example observations and uses one input feature "
        "(Units) to predict Bill with scikit-learn LinearRegression. It uses an "
        "80/20 train-test split with random_state=1. The model does not include "
        "slab rates, fixed charges, taxes, meter type, location, or time-of-use "
        "pricing. Predictions outside the observed range (50–550 units) are "
        "extrapolations and may be unreliable."
    )
