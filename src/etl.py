"""
etl.py
------
Cleans data/raw_transactions.csv and loads a curated dataset into a local
SQLite warehouse (data/warehouse.db). Every cleaning decision is logged and
counted so the pipeline is auditable, not a silent black box.

Run: python src/etl.py
"""
import logging
import sqlite3
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("etl")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "warehouse.db"

VALID_REGIONS = {"North", "South", "East", "West"}


def extract() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "raw_transactions.csv")
    log.info(f"Extracted {len(df):,} raw rows")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    n_start = len(df)
    report = {}

    # 1. Drop exact duplicates
    before = len(df)
    df = df.drop_duplicates()
    report["exact_duplicates_removed"] = before - len(df)

    # 2. Parse dates; drop rows where the date is unparseable ("N/A" etc.)
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    bad_dates = df["order_date"].isna().sum()
    df = df.dropna(subset=["order_date"])
    report["rows_dropped_bad_date"] = int(bad_dates)

    # 3. Normalize region text (strip whitespace, title case), then validate
    df["region"] = df["region"].astype("string").str.strip().str.title()
    invalid_region = ~df["region"].isin(VALID_REGIONS) & df["region"].notna()
    report["region_values_normalized_or_flagged"] = int(invalid_region.sum())
    df.loc[invalid_region, "region"] = pd.NA

    # 4. Impute missing region with the customer's most common region
    #    (falls back to "Unknown" if a customer has no other valid record)
    region_mode = (
        df.dropna(subset=["region"])
        .groupby("customer_id")["region"]
        .agg(lambda s: s.mode().iat[0] if not s.mode().empty else pd.NA)
    )
    missing_region_before = df["region"].isna().sum()
    df["region"] = df["region"].fillna(df["customer_id"].map(region_mode))
    df["region"] = df["region"].fillna("Unknown")
    report["regions_imputed"] = int(missing_region_before)

    # 5. Impute missing unit_price from the product's median price
    missing_price_before = df["unit_price"].isna().sum()
    price_median = df.groupby("product_id")["unit_price"].transform("median")
    df["unit_price"] = df["unit_price"].fillna(price_median)
    report["unit_prices_imputed"] = int(missing_price_before)

    # 6. Fix negative/zero quantities — these represent processing errors,
    #    not real returns (returns aren't in this dataset), so we correct
    #    the sign rather than dropping revenue-bearing rows.
    neg_qty = (df["quantity"] <= 0).sum()
    df["quantity"] = df["quantity"].abs().clip(lower=1)
    report["negative_or_zero_quantities_corrected"] = int(neg_qty)

    # 7. Recompute revenue after cleaning (don't trust the source column)
    df["revenue"] = (df["quantity"] * df["unit_price"]).round(2)

    # 8. Drop any row still missing a critical field after imputation
    before = len(df)
    df = df.dropna(subset=["customer_id", "product_id", "category", "unit_price"])
    report["rows_dropped_unrecoverable"] = before - len(df)

    n_end = len(df)
    log.info(f"Cleaning report: {report}")
    log.info(f"Rows: {n_start:,} -> {n_end:,} ({n_start - n_end:,} removed, "
              f"{(n_start - n_end) / n_start:.2%})")
    return df.reset_index(drop=True)


def load(df: pd.DataFrame) -> None:
    customers = pd.read_csv(DATA_DIR / "customers.csv")
    products = pd.read_csv(DATA_DIR / "products.csv")

    conn = sqlite3.connect(DB_PATH)
    df.to_sql("fact_transactions", conn, if_exists="replace", index=False)
    customers.to_sql("dim_customers", conn, if_exists="replace", index=False)
    products.to_sql("dim_products", conn, if_exists="replace", index=False)

    conn.execute("CREATE INDEX IF NOT EXISTS idx_txn_date ON fact_transactions(order_date)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_txn_customer ON fact_transactions(customer_id)")
    conn.commit()
    conn.close()
    log.info(f"Loaded {len(df):,} clean rows into {DB_PATH}")


def run():
    df = extract()
    df = clean(df)
    load(df)
    return df


if __name__ == "__main__":
    run()
