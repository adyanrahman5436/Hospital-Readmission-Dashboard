-- 1) stays: one row per admission, plus LOS, discharge delay, and the patient's NEXT admission
CREATE OR REPLACE VIEW stays AS
SELECT
    a.*,
    p.gender,
    p.ethnicity,
    (epoch(a.dischtime) - epoch(a.admittime)) / 86400.0 AS los_days,
    (epoch(a.dischtime) - epoch(a.ready_time)) / 3600.0 AS delay_hours,
    LEAD(a.admittime)      OVER w AS next_admittime,
    LEAD(a.admission_type) OVER w AS next_admission_type
FROM admissions a
JOIN patients p USING (subject_id)
WINDOW w AS (PARTITION BY a.subject_id ORDER BY a.admittime);

-- 2) index_stays: the cohort used for 30-day readmission analysis, following CMS-style rules
--    * exclude in-hospital deaths and AMA discharges
--    * exclude discharges in the final 30 days of data (readmission window not fully observed)
--    * a readmission = next admission within 30 days that is NOT elective (i.e. unplanned)
CREATE OR REPLACE VIEW index_stays AS
SELECT
    s.*,
    CASE WHEN s.age < 40 THEN '18-39'
         WHEN s.age < 55 THEN '40-54'
         WHEN s.age < 65 THEN '55-64'
         WHEN s.age < 75 THEN '65-74'
         WHEN s.age < 85 THEN '75-84'
         ELSE '85+' END                                   AS age_band,
    CASE WHEN s.los_days < 2  THEN '<2 days'
         WHEN s.los_days < 4  THEN '2-3 days'
         WHEN s.los_days < 7  THEN '4-6 days'
         WHEN s.los_days < 11 THEN '7-10 days'
         ELSE '11+ days' END                              AS los_bucket,
    CASE WHEN s.delay_hours < 6  THEN '<6 hrs'
         WHEN s.delay_hours < 24 THEN '6-24 hrs'
         WHEN s.delay_hours < 48 THEN '1-2 days'
         ELSE '2+ days' END                               AS delay_bucket,
    CASE WHEN s.prior_admits_12m = 0 THEN '0'
         WHEN s.prior_admits_12m = 1 THEN '1'
         WHEN s.prior_admits_12m = 2 THEN '2'
         ELSE '3+' END                                    AS prior_admits_bucket,
    CASE WHEN s.comorbidity_count IS NULL THEN 'Unknown'
         WHEN s.comorbidity_count <= 1 THEN '0-1'
         WHEN s.comorbidity_count <= 3 THEN '2-3'
         ELSE '4+' END                                    AS comorbidity_bucket,
    CASE WHEN s.icu_stay IS NULL THEN 'Unknown'
         WHEN s.icu_stay = 1 THEN 'ICU stay' ELSE 'No ICU' END AS icu_flag,
    strftime(s.dischtime, '%Y-%m')                        AS disch_month,
    CASE WHEN s.next_admittime IS NOT NULL
          AND (epoch(s.next_admittime) - epoch(s.dischtime)) / 86400.0 <= 30
          AND s.next_admission_type <> 'ELECTIVE'
         THEN 1 ELSE 0 END                                AS readmit_30d
FROM stays s
WHERE s.hospital_expire_flag = 0
  AND s.discharge_location <> 'AMA'
  AND s.dischtime <= (SELECT max(admittime) - INTERVAL 30 DAY FROM admissions);
