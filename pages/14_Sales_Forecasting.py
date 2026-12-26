from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from prophet.serialize import model_from_json

ROOT = Path(__file__).resolve().parents[1] / "models"
MODEL_PATH = ROOT / "sales_forecasting_model.json"
HISTORY_PATH = ROOT / "weekly_sales_history.csv"


@st.cache_resource
def load_model(path, modified_ns):
    return model_from_json(Path(path).read_text(encoding="utf-8"))


@st.cache_data
def load_history(path, modified_ns):
    history = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date")
    return history


def forecast_weeks(model, weeks):
    future = model.make_future_dataframe(
        periods=weeks, freq="W-FRI", include_history=False
    )
    return model.predict(future)


st.set_page_config(page_title="Sales Forecasting", page_icon="📈", layout="wide")
st.title("📈 Sales Forecasting")
st.caption("Weekly retail revenue • Prophet and seasonal naive benchmark")
st.warning("Educational demonstration using historical sales from 2010–2012. Forecasts start after the last recorded week, not today's date. Actual values for the forecast horizon are unavailable.")

if not MODEL_PATH.is_file() or not HISTORY_PATH.is_file():
    st.error("Missing model JSON or weekly sales history CSV. Extract both files into the models folder.")
    st.stop()

try:
    model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    history = load_history(str(HISTORY_PATH), HISTORY_PATH.stat().st_mtime_ns)
    if not history["Date"].is_unique or history["Date"].max() != pd.to_datetime(model.history["ds"]).max():
        raise ValueError("Model and history date ranges do not match.")
except Exception as exc:
    st.error(f"Unable to load matching model and historical data ({type(exc).__name__}). Check Prophet and dependency versions.")
    st.stop()

a, b, c = st.columns(3)
a.metric("Historical weeks", len(history))
b.metric("Prophet test MAPE", "6.10%", delta="-2.99 pp vs baseline", delta_color="inverse")
c.metric("Last observed week", history["Date"].max().strftime("%d %b %Y"))

weeks = st.slider("Forecast horizon (weeks)", min_value=1, max_value=26, value=12)
try:
    forecast = forecast_weeks(model, weeks)
except Exception as exc:
    st.error(f"Forecast could not be generated ({type(exc).__name__}).")
    st.stop()

st.subheader("Historical sales and forecast")
recent = st.checkbox("Show only the last 52 historical weeks", value=False)
visible = history.tail(52) if recent else history

fig, ax = plt.subplots(figsize=(12, 4.8))
ax.plot(visible["Date"], visible["Weekly_Sales"], color="#2563eb", label="Historical sales")
ax.plot(forecast["ds"], forecast["yhat"], color="#dc2626", label="Forecast")
ax.fill_between(
    forecast["ds"].to_numpy(),
    forecast["yhat_lower"].to_numpy(),
    forecast["yhat_upper"].to_numpy(),
    alpha=0.2, color="#dc2626", label="Uncertainty interval"
)
ax.axvline(history["Date"].max(), color="#64748b", linestyle="--", linewidth=1)
ax.set(xlabel="Date", ylabel="Weekly sales revenue")
ax.grid(alpha=.2)
ax.legend()
fig.autofmt_xdate()
st.pyplot(fig)
plt.close(fig)

st.subheader("Forecast details")
table = forecast[["ds", "yhat", "yhat_lower", "yhat_upper", "trend", "yearly"]].copy()
table["ds"] = table["ds"].dt.strftime("%Y-%m-%d")
table = table.rename(columns={
    "ds": "Date", "yhat": "Forecast", "yhat_lower": "Lower bound",
    "yhat_upper": "Upper bound", "trend": "Trend", "yearly": "Annual seasonal effect"
})
st.dataframe(table.round(2), hide_index=True, use_container_width=True)
st.download_button("Download forecast (CSV)", table.round(2).to_csv(index=False).encode("utf-8"), "sales_forecast.csv", "text/csv")

with st.expander("Model evaluation and limitations"):
    st.dataframe(pd.DataFrame({
        "Model": ["Seasonal Naive", "Prophet"],
        "MAE": [4786.04, 3524.30],
        "RMSE": [7231.89, 5287.82],
        "MAPE (%)": [9.09, 6.10]
    }), hide_index=True, use_container_width=True)
    st.write("The metrics come from a chronological 114-week training / 29-week test split. The deployed model was refitted on all 143 weeks. Its forecasts for later weeks have not been validated against actual sales.")
    st.write("The model uses aggregated weekly sales and annual seasonality, without price, holiday or discount regressors. Uncertainty bounds are model estimates, not guarantees.")
