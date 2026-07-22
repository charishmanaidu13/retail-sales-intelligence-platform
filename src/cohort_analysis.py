"""
cohort_analysis.py
-------------------
Builds a monthly cohort retention matrix: for customers who made their
first purchase in month M, what % were still active in month M+1, M+2, etc.

Run: python src/cohort_analysis.py
"""
import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "warehouse.db"


def build_cohort_retention() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(
        "SELECT customer_id, order_date FROM fact_transactions",
        conn, parse_dates=["order_date"],
    )
    conn.close()

    df["order_month"] = df["order_date"].values.astype("datetime64[M]")
    first_purchase = df.groupby("customer_id")["order_month"].min().rename("cohort_month")
    df = df.merge(first_purchase, on="customer_id")

    df["period_number"] = (
        (df["order_month"].dt.year - df["cohort_month"].dt.year) * 12
        + (df["order_month"].dt.month - df["cohort_month"].dt.month)
    )

    cohort_data = (
        df.groupby(["cohort_month", "period_number"])["customer_id"]
        .nunique()
        .reset_index()
    )
    cohort_pivot = cohort_data.pivot(index="cohort_month", columns="period_number", values="customer_id")
    cohort_sizes = cohort_pivot.iloc[:, 0]
    retention = cohort_pivot.divide(cohort_sizes, axis=0).round(3) * 100

    return retention


def run():
    retention = build_cohort_retention()
    print("Monthly cohort retention (%) — rows = signup cohort, columns = months since first purchase\n")
    print(retention.round(1).to_string())

    out_path = Path(__file__).resolve().parent.parent / "reports" / "cohort_retention.csv"
    retention.to_csv(out_path)
    print(f"\nSaved -> {out_path}")
    return retention


if __name__ == "__main__":
    run()
