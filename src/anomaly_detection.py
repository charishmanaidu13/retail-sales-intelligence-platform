"""
anomaly_detection.py
---------------------
Flags anomalous days in daily revenue using two independent methods, then
flags a day only if BOTH agree — reduces false positives vs. either method
alone:
  1. Rolling z-score (statistical, interpretable)
  2. Isolation Forest (learns non-linear patterns, catches things z-score misses)

Run: python src/anomaly_detection.py
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "warehouse.db"
ROLLING_WINDOW = 14
Z_THRESHOLD = 2.5


def load_daily_revenue() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(
        "SELECT order_date, revenue FROM fact_transactions", conn, parse_dates=["order_date"]
    )
    conn.close()
    daily = df.groupby("order_date")["revenue"].sum().asfreq("D").fillna(0).reset_index()
    daily.columns = ["date", "revenue"]
    return daily


def rolling_zscore_flags(daily: pd.DataFrame) -> pd.Series:
    roll_mean = daily["revenue"].rolling(ROLLING_WINDOW, min_periods=7).mean()
    roll_std = daily["revenue"].rolling(ROLLING_WINDOW, min_periods=7).std()
    z = (daily["revenue"] - roll_mean) / roll_std
    return z.abs() > Z_THRESHOLD


def isolation_forest_flags(daily: pd.DataFrame) -> pd.Series:
    # Include day-of-week so the model doesn't flag normal weekly patterns
    features = pd.DataFrame({
        "revenue": daily["revenue"],
        "dow": daily["date"].dt.dayofweek,
    })
    iso = IsolationForest(contamination=0.05, random_state=42)
    preds = iso.fit_predict(features)
    return pd.Series(preds == -1, index=daily.index)


def run():
    daily = load_daily_revenue()
    daily["zscore_flag"] = rolling_zscore_flags(daily)
    daily["isoforest_flag"] = isolation_forest_flags(daily)
    daily["anomaly"] = daily["zscore_flag"] & daily["isoforest_flag"]

    anomalies = daily[daily["anomaly"]].copy()
    print(f"Flagged {len(anomalies)} anomalous days out of {len(daily)} "
          f"({len(anomalies) / len(daily):.1%}) where both methods agree:\n")
    print(anomalies[["date", "revenue"]].to_string(index=False))

    out_path = Path(__file__).resolve().parent.parent / "reports" / "anomalies.csv"
    daily.to_csv(out_path, index=False)
    print(f"\nSaved full flagged series -> {out_path}")
    return daily


if __name__ == "__main__":
    run()
