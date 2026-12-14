-- Share of applications without bank_months_count (coded -1)
SELECT month,
       100.0 * AVG(CASE WHEN bank_months_count = -1 THEN 1 ELSE 0 END) AS missing_pct
FROM applications
GROUP BY month
ORDER BY month;
