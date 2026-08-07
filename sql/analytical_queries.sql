-- 1. Portfolio Risk by Region (Using JOINs and Aggregations)
-- Identifies which states have the highest default rates to adjust regional interest rates.
SELECT 
    c.region,
    COUNT(l.loan_id) AS total_loans,
    SUM(CASE WHEN ls.status IN ('Charged Off', 'Default') THEN 1 ELSE 0 END) AS default_count,
    ROUND(100.0 * SUM(CASE WHEN ls.status IN ('Charged Off', 'Default') THEN 1 ELSE 0 END) / COUNT(l.loan_id), 2) AS default_rate_pct
FROM customers c
JOIN loans l ON c.customer_id = l.customer_id
JOIN loan_status ls ON l.loan_id = ls.loan_id
GROUP BY c.region
HAVING total_loans > 1000
ORDER BY default_rate_pct DESC;

-- 2. Customer Debt-to-Income Risk (Using Correlated Subqueries)
-- Flags customers whose requested loan amount is higher than their region's average.
SELECT 
    c.customer_id, 
    c.region, 
    l.loan_amnt,
    c.annual_inc
FROM customers c
JOIN loans l ON c.customer_id = l.customer_id
WHERE l.loan_amnt > (
    SELECT AVG(l2.loan_amnt)
    FROM loans l2
    JOIN customers c2 ON l2.customer_id = c2.customer_id
    WHERE c2.region = c.region
)
LIMIT 50;