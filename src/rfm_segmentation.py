"""
rfm_segmentation.py
--------------------
Recency / Frequency / Monetary customer segmentation using K-Means, with
the standard elbow-method justification for choosing k rather than picking
a cluster count arbitrarily.

Run: python src/rfm_segmentation.py
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "warehouse.db"

SEGMENT_LABELS = {
    0: "At Risk",
    1: "Loyal / Core",
    2: "Champions",
    3: "New / Low-Value",
}


def build_rfm_table(as_of: str | None = None) -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(
        "SELECT customer_id, order_id, order_date, revenue FROM fact_transactions",
        conn, parse_dates=["order_date"],
    )
    conn.close()

    snapshot_date = pd.Timestamp(as_of) if as_of else df["order_date"].max() + pd.Timedelta(days=1)

    rfm = df.groupby("customer_id").agg(
        recency_days=("order_date", lambda x: (snapshot_date - x.max()).days),
        frequency=("order_id", "nunique"),
        monetary=("revenue", "sum"),
    ).reset_index()

    return rfm


def choose_k_via_elbow(X_scaled: np.ndarray, k_range=range(2, 8)) -> tuple[int, list]:
    """Returns the elbow k (largest drop in inertia decrease) and the inertia curve."""
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    # Elbow heuristic: point of maximum second-derivative (curvature)
    deltas = np.diff(inertias)
    second_deltas = np.diff(deltas)
    elbow_idx = int(np.argmax(second_deltas)) + 1  # +1 to align index with k_range
    elbow_k = list(k_range)[elbow_idx]
    return elbow_k, list(zip(k_range, inertias))


def segment_customers(rfm: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    features = rfm[["recency_days", "frequency", "monetary"]].copy()
    # Log-transform monetary/frequency (heavily right-skewed) before scaling
    features["frequency"] = np.log1p(features["frequency"])
    features["monetary"] = np.log1p(features["monetary"])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    k, inertia_curve = choose_k_via_elbow(X_scaled)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    rfm["cluster"] = km.fit_predict(X_scaled)

    # Rank clusters by monetary value so label assignment is meaningful,
    # not dependent on KMeans' arbitrary cluster ordering
    cluster_value = rfm.groupby("cluster")["monetary"].mean().sort_values(ascending=False)
    rank_map = {cluster: rank for rank, cluster in enumerate(cluster_value.index)}
    rfm["value_rank"] = rfm["cluster"].map(rank_map)

    labels_by_rank = {0: "Champions", 1: "Loyal / Core", 2: "At Risk", 3: "New / Low-Value"}
    rfm["segment"] = rfm["value_rank"].map(lambda r: labels_by_rank.get(r, f"Segment {r}"))

    meta = {"k": k, "inertia_curve": inertia_curve}
    return rfm, meta


def run():
    rfm = build_rfm_table()
    rfm, meta = segment_customers(rfm)

    print(f"Chosen k (elbow method): {meta['k']}")
    print("\nSegment summary:")
    summary = rfm.groupby("segment").agg(
        customers=("customer_id", "count"),
        avg_recency_days=("recency_days", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
    ).round(1).sort_values("avg_monetary", ascending=False)
    print(summary.to_string())

    out_path = Path(__file__).resolve().parent.parent / "reports" / "rfm_segments.csv"
    rfm.to_csv(out_path, index=False)
    print(f"\nSaved full RFM table -> {out_path}")
    return rfm, meta


if __name__ == "__main__":
    run()
