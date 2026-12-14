-- Payment type with the highest fraud rate, among those with at least 1000 applications
WITH by_payment AS (
    SELECT month,
           payment_type,
           100.0 * AVG(fraud_bool) AS fraud_pct
    FROM applications
    GROUP BY month, payment_type
    HAVING COUNT(*) >= 1000
),
ranked AS (
    SELECT month,
           payment_type,
           fraud_pct,
           ROW_NUMBER() OVER (PARTITION BY month ORDER BY fraud_pct DESC) AS rn
    FROM by_payment
)
SELECT month,
       payment_type,
       fraud_pct
FROM ranked
WHERE rn = 1
ORDER BY month;
