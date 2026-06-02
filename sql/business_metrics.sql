-- Core business metrics for the AI business analytics dashboard.
-- This file documents the KPI definitions used by src/pipeline.py.

WITH valid_orders AS (
    SELECT
        order_id,
        customer_id,
        order_month,
        region,
        product_category,
        campaign_id,
        net_revenue
    FROM fact_orders
),
customer_repurchase AS (
    SELECT
        customer_id,
        CASE WHEN COUNT(DISTINCT order_id) >= 2 THEN 1.0 ELSE 0.0 END AS is_repurchase_customer
    FROM valid_orders
    GROUP BY customer_id
)
SELECT
    SUM(v.net_revenue) AS total_revenue,
    COUNT(DISTINCT v.order_id) AS total_orders,
    COUNT(DISTINCT v.customer_id) AS total_customers,
    SUM(v.net_revenue) / COUNT(DISTINCT v.order_id) AS aov,
    AVG(c.is_repurchase_customer) AS repurchase_rate
FROM valid_orders v
JOIN customer_repurchase c
    ON v.customer_id = c.customer_id;

