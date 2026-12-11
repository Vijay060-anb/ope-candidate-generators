import duckdb

LOGS = "'logs_A.parquet'"

print("=== 1. Overview ===")
duckdb.sql(f"""
    SELECT COUNT(*)                    AS rows,
           AVG(reward)                 AS click_rate,
           COUNT(DISTINCT shown_item)  AS distinct_products_shown
    FROM {LOGS}
""").show()

print("=== 2. Propensity buckets: how sure was the system? ===")
duckdb.sql(f"""
    SELECT CASE
             WHEN propensity < 0.001 THEN '1: < 0.001'
             WHEN propensity < 0.01  THEN '2: 0.001 - 0.01'
             WHEN propensity < 0.1   THEN '3: 0.01 - 0.1'
             WHEN propensity < 0.5   THEN '4: 0.1 - 0.5'
             ELSE                         '5: >= 0.5'
           END                         AS bucket,
           COUNT(*)                    AS rows,
           ROUND(AVG(reward), 3)       AS click_rate
    FROM {LOGS}
    GROUP BY bucket
    ORDER BY bucket
""").show()

print("=== 3. The 10 most shown products ===")
duckdb.sql(f"""
    SELECT shown_item,
           COUNT(*)                    AS times_shown,
           ROUND(AVG(reward), 3)       AS click_rate
    FROM {LOGS}
    GROUP BY shown_item
    ORDER BY times_shown DESC
    LIMIT 10
""").show()

print("=== 4. Coverage: how many of the 2000 products have data? ===")
duckdb.sql(f"""
    SELECT COUNT(*)                                  AS products_shown,
           2000 - COUNT(*)                           AS products_never_shown,
           SUM(CASE WHEN n < 10 THEN 1 ELSE 0 END)   AS products_shown_under_10_times
    FROM (SELECT shown_item, COUNT(*) AS n FROM {LOGS} GROUP BY shown_item)
""").show()
