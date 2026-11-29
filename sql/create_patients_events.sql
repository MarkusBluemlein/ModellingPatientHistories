-- ==============================================================================
-- Skript:       create_patients_events.sql
-- Datum:        2026-11-05
-- Thema:        Materialisierte Sicht mv_patient_events (Episoden aller Patienten)
--
-- Inhalt:
-- Stellt eine einheitliche Episodentabelle aus den Modulen hosp und icu bereit:
--   hosp = Krankenhausaufnahmen (mimiciv_hosp.admissions)
--   icu  = Intensivaufenthalte (mimiciv_icu.icustays)
--   ed   = Notaufnahmeaufenthalte (mimiciv_hosp.transfers, eventtype 'ED')
-- Die Notaufnahme stammt aus transfers und nicht aus mimiciv_ed.edstays: edstays
-- (MIMIC-IV-ED) deckt nur 2011-2019 ab, transfers dagegen den gesamten Zeitraum
-- 2008-2022 von MIMIC-IV v3.1; jeder Aufenthalt aus edstays ist auch in transfers
-- enthalten (Johnson et al. 2023a, MIMIC-IV-ED; Pruefung vom 04.11.2026).
--
-- Regeln:
--   - Episoden ohne Beginn werden ausgeschlossen.
--   - Zeiten werden auf das Datum reduziert (::date), weil das Sterbedatum dod
--     nur tagesgenau vorliegt.
--   - Fehlendes Ende = Beginn; Ende vor Beginn wird auf den Beginn gesetzt
--     (Robustheitsregel GREATEST). In MIMIC-IV v3.1 betrifft das 175 Aufnahmen und
--     8 Notaufnahmen; nach der Reduktion auf das Datum aendert sich nichts.
--   - Es wird KEIN Patient ausgeschlossen. Ausschluesse (z. B. inkonsistente
--     Mortalitaet) kennzeichnet mv_patient_index; die Pipeline zaehlt sie im
--     Kohortenfluss.
-- ==============================================================================

DROP MATERIALIZED VIEW IF EXISTS mimiciv_derived.mv_patient_index;
DROP MATERIALIZED VIEW IF EXISTS mimiciv_derived.mv_patient_events;

CREATE MATERIALIZED VIEW mimiciv_derived.mv_patient_events AS

WITH hosp AS (
    SELECT
        subject_id,
        hadm_id,
        NULL::bigint                       AS stay_id,
        admittime::date                    AS starttime,
        COALESCE(dischtime, admittime)::date AS endtime,
        'hosp'::text                       AS event_type,
        'mimiciv_hosp.admissions'::text    AS source_table
    FROM mimiciv_hosp.admissions
    WHERE admittime IS NOT NULL
),

icu AS (
    SELECT
        subject_id,
        hadm_id,
        stay_id::bigint                    AS stay_id,
        intime::date                       AS starttime,
        COALESCE(outtime, intime)::date    AS endtime,
        'icu'::text                        AS event_type,
        'mimiciv_icu.icustays'::text       AS source_table
    FROM mimiciv_icu.icustays
    WHERE intime IS NOT NULL
),

ed AS (
    SELECT
        subject_id,
        hadm_id,
        transfer_id::bigint                AS stay_id,
        intime::date                       AS starttime,
        COALESCE(outtime, intime)::date    AS endtime,
        'ed'::text                         AS event_type,
        'mimiciv_hosp.transfers'::text     AS source_table
    FROM mimiciv_hosp.transfers
    WHERE LOWER(eventtype) = 'ed'
      AND intime IS NOT NULL
),

events AS (
    SELECT * FROM hosp
    UNION ALL
    SELECT * FROM icu
    UNION ALL
    SELECT * FROM ed
)

SELECT
    subject_id,
    hadm_id,
    stay_id,
    starttime,
    GREATEST(starttime, endtime) AS endtime,
    event_type,
    source_table
FROM events;


CREATE INDEX ix_mv_events_subject
    ON mimiciv_derived.mv_patient_events (subject_id);

CREATE INDEX ix_mv_events_subject_span
    ON mimiciv_derived.mv_patient_events (subject_id, starttime, endtime);
