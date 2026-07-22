"""
generate_data.py
-----------------
Generates a realistic synthetic retail transactions dataset:
- 2 years of daily transactions
- Seasonality (holiday spikes), weekly patterns, year-over-year growth trend
- 5 product categories, 4 regions, ~1200 customers
- Deliberately injected data-quality issues (nulls, duplicates, bad types,
  negative quantities) so the ETL stage has real work to do
- Deliberately injected revenue anomalies (a supply-chain outage dip, a
  flash-sale spike) so the anomaly detector has something real to find

Run: python src/generate_data.py
Output: data/raw_transactions.csv
"""
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from faker import Faker

fake = Faker()
Faker.seed(42)
random.seed(42)
np.random.seed(42)

START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2025, 12, 31)
N_CUSTOMERS = 1200
N_PRODUCTS = 60

CATEGORIES = {
    "Electronics": (40, 900),
    "Home & Kitchen": (15, 350),
    "Apparel": (10, 180),
    "Beauty": (8, 120),
    "Sports & Outdoors": (12, 400),
}
REGIONS = ["North", "South", "East", "West"]

# ---- Reference tables -------------------------------------------------

customers = pd.DataFrame({
    "customer_id": [f"CUST-{i:05d}" for i in range(1, N_CUSTOMERS + 1)],
    "signup_date": [
        fake.date_between(start_date=START_DATE - timedelta(days=400), end_date=END_DATE)
        for _ in range(N_CUSTOMERS)
    ],
    "region": [random.choice(REGIONS) for _ in range(N_CUSTOMERS)],
})

products = []
for i in range(1, N_PRODUCTS + 1):
    cat = random.choice(list(CATEGORIES.keys()))
    lo, hi = CATEGORIES[cat]
    products.append({
        "product_id": f"PROD-{i:04d}",
        "category": cat,
        "unit_price": round(random.uniform(lo, hi), 2),
    })
products = pd.DataFrame(products)

# ---- Daily order-volume curve: trend + weekly + yearly seasonality ----

days = pd.date_range(START_DATE, END_DATE, freq="D")
day_idx = np.arange(len(days))

trend = 1.0 + day_idx / len(day_idx) * 0.6  # ~60% growth over 2 years
weekly = 1.0 + 0.25 * np.sin(2 * np.pi * (day_idx % 7) / 7 - 1.2)
yearly = 1.0 + 0.35 * np.sin(2 * np.pi * (day_idx % 365.25) / 365.25 - 1.6)

# Holiday spikes: late Nov (Black Friday-ish) and late Dec
holiday_boost = np.ones(len(days))
for i, d in enumerate(days):
    if d.month == 11 and 22 <= d.day <= 29:
        holiday_boost[i] *= 2.4
    if d.month == 12 and 15 <= d.day <= 25:
        holiday_boost[i] *= 1.8
    if d.month == 7 and 10 <= d.day <= 12:  # mid-year flash sale spike (anomaly)
        holiday_boost[i] *= 3.0

# Injected anomaly: supply-chain outage dip (Mar 2025, ~10 days)
outage_mask = (days >= datetime(2025, 3, 3)) & (days <= datetime(2025, 3, 12))
outage_factor = np.where(outage_mask, 0.25, 1.0)

base_orders_per_day = 55
expected_orders = (
    base_orders_per_day * trend * weekly * yearly * holiday_boost * outage_factor
)
expected_orders = np.clip(expected_orders, 3, None)

orders_per_day = np.random.poisson(expected_orders)

# ---- Generate transactions ---------------------------------------------

rows = []
order_id = 1
for day, n_orders in zip(days, orders_per_day):
    for _ in range(n_orders):
        cust = customers.sample(1).iloc[0]
        prod = products.sample(1).iloc[0]
        qty = np.random.choice([1, 1, 1, 2, 2, 3, 5], p=[0.35, 0.2, 0.15, 0.15, 0.08, 0.05, 0.02])
        unit_price = prod["unit_price"] * np.random.uniform(0.92, 1.05)  # small price noise
        rows.append({
            "order_id": f"ORD-{order_id:07d}",
            "order_date": day.strftime("%Y-%m-%d"),
            "customer_id": cust["customer_id"],
            "region": cust["region"],
            "product_id": prod["product_id"],
            "category": prod["category"],
            "quantity": qty,
            "unit_price": round(unit_price, 2),
        })
        order_id += 1

df = pd.DataFrame(rows)
df["revenue"] = (df["quantity"] * df["unit_price"]).round(2)

# ---- Inject realistic data-quality issues for the ETL stage to fix ----

n = len(df)

# 1) Nulls in region and unit_price (~1.5%)
null_idx = np.random.choice(n, size=int(n * 0.015), replace=False)
df.loc[null_idx, "region"] = None
null_idx2 = np.random.choice(n, size=int(n * 0.01), replace=False)
df.loc[null_idx2, "unit_price"] = None

# 2) A batch of exact duplicate rows (~0.5%) — simulates a retry-without-idempotency bug
dupes = df.sample(int(n * 0.005), random_state=1)
df = pd.concat([df, dupes], ignore_index=True)

# 3) Some negative/zero quantities from returns processed incorrectly (~0.3%)
neg_idx = np.random.choice(df.index, size=int(n * 0.003), replace=False)
df.loc[neg_idx, "quantity"] = -abs(df.loc[neg_idx, "quantity"])

# 4) Inconsistent region capitalization/spacing (~1%) — common real-world mess
messy_idx = np.random.choice(df.index, size=int(n * 0.01), replace=False)
df.loc[messy_idx, "region"] = df.loc[messy_idx, "region"].apply(
    lambda r: f" {r.lower()} " if isinstance(r, str) else r
)

# 5) A few malformed dates stored as text (~0.1%)
bad_date_idx = np.random.choice(df.index, size=max(1, int(n * 0.001)), replace=False)
df.loc[bad_date_idx, "order_date"] = "N/A"

df = df.sample(frac=1, random_state=7).reset_index(drop=True)  # shuffle rows

df.to_csv("data/raw_transactions.csv", index=False)
customers.to_csv("data/customers.csv", index=False)
products.to_csv("data/products.csv", index=False)

print(f"Generated {len(df):,} raw transaction rows -> data/raw_transactions.csv")
print(f"Customers: {len(customers):,} -> data/customers.csv")
print(f"Products: {len(products):,} -> data/products.csv")
