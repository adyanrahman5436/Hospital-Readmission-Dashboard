-- Average occupied beds per calendar day = bed-hours used that day / 24.
-- {scope} and {pct} are filled in by src/simulation.py (scope comes from a whitelist,
-- pct is a validated float).  Scenario: discharges happen earlier by pct * (discharge delay).
WITH stay_intervals AS (
    SELECT
        epoch(admittime) AS a,
        epoch(dischtime)
          - CASE WHEN {scope} THEN {pct} ELSE 0 END * (epoch(dischtime) - epoch(ready_time)) AS d
    FROM admissions
),
days AS (
    SELECT CAST(g AS DATE) AS day, epoch(CAST(g AS TIMESTAMP)) AS t0
    FROM generate_series(DATE '{d0}', DATE '{d1}', INTERVAL 1 DAY) AS t(g)
)
SELECT day,
       COALESCE(SUM(least(d, t0 + 86400) - greatest(a, t0)), 0) / 86400.0 AS census
FROM days
LEFT JOIN stay_intervals s ON s.a < t0 + 86400 AND s.d > t0
GROUP BY day
ORDER BY day;
