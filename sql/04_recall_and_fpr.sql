-- Share of frauds caught and share of honest customers blocked
SELECT a.month,
       100.0 * AVG(CASE WHEN s.flagged THEN 1 ELSE 0 END)
             FILTER (WHERE a.fraud_bool = 1) AS recall_pct,
       100.0 * AVG(CASE WHEN s.flagged THEN 1 ELSE 0 END)
             FILTER (WHERE a.fraud_bool = 0) AS fpr_pct
FROM applications AS a
JOIN scores AS s ON a.application_id = s.application_id
GROUP BY a.month
ORDER BY a.month;
