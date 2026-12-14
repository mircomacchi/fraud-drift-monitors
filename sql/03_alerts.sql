-- Alerts raised and frauds missed, months 5 to 7
SELECT a.month,
       COUNT(*) FILTER (WHERE s.flagged)                          AS alerts,
       COUNT(*) FILTER (WHERE a.fraud_bool = 1 AND NOT s.flagged) AS missed_frauds
FROM applications AS a
JOIN scores AS s ON a.application_id = s.application_id
GROUP BY a.month
ORDER BY a.month;
