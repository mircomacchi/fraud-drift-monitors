-- Fraud rate and its change from the month before, in percentage points
WITH monthly AS (
    SELECT month,
           100.0 * AVG(fraud_bool) AS fraud_pct
    FROM applications
    GROUP BY month
)
SELECT month,
       fraud_pct,
       fraud_pct - LAG(fraud_pct) OVER (ORDER BY month) AS change
FROM monthly
ORDER BY month;
