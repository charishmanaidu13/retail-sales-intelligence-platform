"""
sql_analysis.py
----------------
Runs advanced SQL directly against the warehouse (window functions, CTEs,
ranking) — proving SQL depth beyond basic SELECT/GROUP BY, per the resume
line "SQL-based querying for large-scale structured data analysis."

Run: python src/sql_analysis.py
"""
import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "warehouse.db"


def get_conn():
    return sqlite3.connect(DB_PATH)


MONTHLY_REVENUE_WITH_GROWTH = """
WITH monthly AS (
    SELECT
        strftime('%Y-%m', order_date) AS month,
        SUM(revenue) AS revenue,
        COUNT(DISTINCT order_id) AS orders,
        COUNT(DISTINCT customer_id) AS active_customers
    FROM fact_transactions
    GROUP BY 1
)
SELECT
    month,
    revenue,
    orders,
    active_customers,
    ROUND(revenue / orders, 2) AS avg_order_value,
    ROUND(
        100.0 * (revenue - LAG(revenue) OVER (ORDER BY month))
        / NULLIF(LAG(revenue) OVER (ORDER BY month), 0),
        1
    ) AS mom_growth_pct,
    ROUND(AVG(revenue) OVER (ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2)
        AS revenue_3mo_moving_avg
FROM monthly
ORDER BY month;
"""

TOP_PRODUCTS_PER_REGION = """
WITH product_region_sales AS (
    SELECT
        region,
        category,
        SUM(revenue) AS revenue,
        RANK() OVER (PARTITION BY region ORDER BY SUM(revenue) DESC) AS rank_in_region
    FROM fact_transactions
    GROUP BY region, category
)
SELECT region, category, revenue, rank_in_region
FROM product_region_sales
WHERE rank_in_region <= 3
ORDER BY region, rank_in_region;
"""

CUSTOMER_RUNNING_TOTAL = """
SELECT
    customer_id,
    order_date,
    revenue,
    SUM(revenue) OVER (
        PARTITION BY customer_id ORDER BY order_date
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_customer_ltv
FROM fact_transactions
WHERE customer_id = (
    SELECT customer_id FROM fact_transactions
    GROUP BY customer_id ORDER BY SUM(revenue) DESC LIMIT 1
)
ORDER BY order_date;
"""

REPEAT_PURCHASE_RATE = """
WITH order_counts AS (
    SELECT customer_id, COUNT(DISTINCT order_id) AS n_orders
    FROM fact_transactions
    GROUP BY customer_id
)
SELECT
    COUNT(*) AS total_customers,
    SUM(CASE WHEN n_orders > 1 THEN 1 ELSE 0 END) AS repeat_customers,
    ROUND(100.0 * SUM(CASE WHEN n_orders > 1 THEN 1 ELSE 0 END) / COUNT(*), 1)
        AS repeat_purchase_rate_pct
FROM order_counts;
"""


def run_all():
    conn = get_conn()
    results = {
        "Monthly revenue, MoM growth, 3-mo moving average (window functions)":
            pd.read_sql(MONTHLY_REVENUE_WITH_GROWTH, conn),
        "Top 3 categories per region (RANK() + CTE)":
            pd.read_sql(TOP_PRODUCTS_PER_REGION, conn),
        "Running lifetime value for the top customer (running total)":
            pd.read_sql(CUSTOMER_RUNNING_TOTAL, conn),
        "Repeat purchase rate (CTE aggregation)":
            pd.read_sql(REPEAT_PURCHASE_RATE, conn),
    }
    conn.close()
    for title, res in results.items():
        print(f"\n=== {title} ===")
        print(res.head(10).to_string(index=False))
    return results


if __name__ == "__main__":
    run_all()
