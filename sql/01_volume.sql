-- Applications, frauds and fraud rate in each month
SELECT month,
       COUNT(*)                AS applications,
       SUM(fraud_bool)         AS frauds,
       100.0 * AVG(fraud_bool) AS fraud_pct
FROM applications
GROUP BY month
ORDER BY month;
