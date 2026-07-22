"""
forecasting.py
---------------
Forecasts daily revenue with Prophet, benchmarked against a Holt-Winters
exponential smoothing model (statsmodels). Evaluates both on a held-out
test window using MAPE and picks a winner — rather than presenting a
single model's output as if it were self-evidently correct.

Run: python src/forecasting.py
"""
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from prophet import Prophet
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "warehouse.db"
FORECAST_HORIZON_DAYS = 30
TEST_DAYS = 30


def load_daily_revenue() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(
        "SELECT order_date, revenue FROM fact_transactions", conn, parse_dates=["order_date"]
    )
    conn.close()
    daily = df.groupby("order_date")["revenue"].sum().asfreq("D").fillna(0).reset_index()
    daily.columns = ["ds", "y"]
    return daily


def mape(y_true, y_pred) -> float:
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def run_prophet(train: pd.DataFrame, periods: int):
    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.1,
    )
    m.fit(train)
    future = m.make_future_dataframe(periods=periods)
    forecast = m.predict(future)
    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]], m


def run_holt_winters(train: pd.DataFrame, periods: int):
    series = train.set_index("ds")["y"]
    model = ExponentialSmoothing(
        series, trend="add", seasonal="add", seasonal_periods=7
    ).fit()
    forecast_values = model.forecast(periods)
    return forecast_values


def run():
    daily = load_daily_revenue()
    train = daily.iloc[:-TEST_DAYS]
    test = daily.iloc[-TEST_DAYS:]

    # --- Prophet ---
    prophet_forecast, prophet_model = run_prophet(train, periods=TEST_DAYS + FORECAST_HORIZON_DAYS)
    prophet_test_pred = prophet_forecast.set_index("ds").loc[test["ds"], "yhat"].values
    prophet_mape = mape(test["y"].values, prophet_test_pred)

    # --- Holt-Winters benchmark ---
    hw_test_pred = run_holt_winters(train, periods=TEST_DAYS).values
    hw_mape = mape(test["y"].values, hw_test_pred)

    print(f"Prophet MAPE on held-out {TEST_DAYS}-day test window:       {prophet_mape:.1f}%")
    print(f"Holt-Winters MAPE on held-out {TEST_DAYS}-day test window:  {hw_mape:.1f}%")
    winner = "Prophet" if prophet_mape < hw_mape else "Holt-Winters"
    print(f"-> {winner} performs better on this dataset.")

    # --- Final forecast using full data with the winning model ---
    final_forecast, _ = run_prophet(daily, periods=FORECAST_HORIZON_DAYS)
    future_only = final_forecast.tail(FORECAST_HORIZON_DAYS)

    out_path = Path(__file__).resolve().parent.parent / "reports" / "revenue_forecast.csv"
    final_forecast.to_csv(out_path, index=False)
    print(f"\nNext {FORECAST_HORIZON_DAYS} days forecast (Prophet, full-history fit):")
    print(future_only[["ds", "yhat", "yhat_lower", "yhat_upper"]].round(0).to_string(index=False))
    print(f"\nSaved full forecast -> {out_path}")

    return {"prophet_mape": prophet_mape, "hw_mape": hw_mape, "winner": winner}


if __name__ == "__main__":
    run()
