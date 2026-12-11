import duckdb

duckdb.sql("""
    SELECT c.name,
           c.category,
           COUNT(*)               AS times_shown,
           ROUND(AVG(l.reward), 3) AS click_rate
    FROM 'logs_A.parquet'  AS l
    JOIN 'catalog.parquet' AS c
      ON l.shown_item = c.item_id
    GROUP BY c.name, c.category
    ORDER BY times_shown DESC
    LIMIT 10
""").show()

duckdb.sql("""
    SELECT c.category,
           COUNT(*)                AS times_shown,
           ROUND(AVG(l.reward), 3) AS click_rate
    FROM 'logs_A.parquet'  AS l
    JOIN 'catalog.parquet' AS c ON l.shown_item = c.item_id
    GROUP BY c.category
    ORDER BY times_shown DESC
""").show()
