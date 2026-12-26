from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1] / "models"
FEATURES = ["Hour", "Month", "DayOfWeek", "IsWeekend", "Lag_1", "Lag_24", "Lag_168",
            "Rolling_Mean_24", "Rolling_Mean_168"]

@st.cache_resource
def load_model(path, modified_ns):
    model = XGBRegressor()
    model.load_model(str(path))
    if model.get_booster().feature_names != FEATURES:
        raise ValueError("Model feature order does not match the application.")
    return model

@st.cache_data
def load_history(path, modified_ns):
    frame = pd.read_csv(path, parse_dates=["Datetime"]).set_index("Datetime").sort_index()
    series = frame["PJME_MW_Filled"].astype(float)
    if len(series) < 168 or series.isna().any() or not series.index.is_unique:
        raise ValueError("At least 168 complete, unique hourly observations are required.")
    if not (series.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("Hourly observations must be consecutive.")
    return series

def forecast_hours(model, series, hours):
    history = series.copy()
    rows = []
    for _ in range(hours):
        date = history.index[-1] + pd.Timedelta(hours=1)
        x = pd.DataFrame([[date.hour, date.month, date.dayofweek, int(date.dayofweek >= 5),
                           history.iloc[-1], history.iloc[-24], history.iloc[-168],
                           history.tail(24).mean(), history.tail(168).mean()]], columns=FEATURES)
        value = float(model.predict(x)[0])
        rows.append((date, value))
        history.loc[date] = value
    return pd.DataFrame(rows, columns=["Datetime", "Predicted_MW"]).set_index("Datetime")

def main():
    st.set_page_config(page_title="Electricity Demand Forecasting", page_icon="⚡", layout="wide")
    st.title("⚡ Electricity Demand Forecasting")
    st.caption("PJM East · Hourly demand (MW) · XGBoost")
    st.warning("Historical educational demonstration. Data ends on 3 August 2018. Forecasts start immediately after the dataset, not today. The one-hour test metrics do not establish multi-hour recursive accuracy.")
    try:
        mp = ROOT / "electricity_forecasting_model.json"
        hp = ROOT / "electricity_history.csv"
        model = load_model(mp, mp.stat().st_mtime_ns)
        history = load_history(hp, hp.stat().st_mtime_ns)
        results = pd.read_csv(ROOT / "model_results.csv")
    except Exception as exc:
        st.error(f"Could not load project artifacts: {exc}")
        st.stop()
    score = results.loc[results["Model"] == "XGBoost"].iloc[0]
    a,b,c = st.columns(3)
    a.metric("Test MAPE", f'{score["MAPE (%)"]:.2f}%')
    b.metric("Test MAE", f'{score["MAE"]:,.2f} MW')
    c.metric("Test RMSE", f'{score["RMSE"]:,.2f} MW')
    st.subheader("Forecast from the final observation")
    hours = st.slider("Forecast horizon (hours)", 1, 24, 2)
    forecast = forecast_hours(model, history, hours)
    fig, ax = plt.subplots(figsize=(12, 4))
    historical = history.tail(72)
    ax.plot(historical.index, historical.values, color="#2463a6", label="Historical demand")
    linked = pd.concat([history.tail(1), forecast["Predicted_MW"]])
    ax.plot(linked.index, linked.values, color="#d94b48", linestyle="--", marker=".", label="Recursive forecast")
    ax.axvline(history.index[-1], color="grey", linestyle=":", alpha=.6)
    ax.set_ylabel("Demand (MW)")
    ax.legend()
    ax.grid(alpha=.2)
    fig.autofmt_xdate()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(forecast.round(2), use_container_width=True)
    st.download_button("Download forecast CSV", forecast.to_csv().encode("utf-8"), "electricity_forecast.csv", "text/csv")
    st.subheader("Chronological one-hour-ahead test results")
    st.dataframe(results.sort_values("MAPE (%)").round(2), hide_index=True, use_container_width=True)
    st.caption("Data source: [Hourly Energy Consumption on Kaggle](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption).")

if __name__ == "__main__":
    main()
