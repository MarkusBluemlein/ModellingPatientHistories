-- ==============================================================================
-- Skript:       create_patients_index.sql
-- Datum:        2026-11-05
-- Thema:        Materialisierte Sicht mv_patient_index (eine Zeile je Patient)
--
-- Inhalt:
-- Eine Zeile fuer JEDEN Patienten aus mimiciv_hosp.patients mit Kontaktspanne,
-- Beobachtungszeitraum, Endpunkt und Ausschlusskennzeichen. Voraussetzung:
-- create_patients_events.sql wurde zuvor ausgefuehrt.
--
-- Begriffe:
--   first_contact   fruehester Beginn einer HOSP-, ICU- oder ED-Episode
--   last_contact    spaetestes Ende einer HOSP- oder ED-Episode. ICU-Aufenthalte
--                   liegen innerhalb eines Krankenhausaufenthalts und zaehlen
--                   fuer das Ende nicht gesondert.
--   censoring_end   last_contact + 366 Tage. MIMIC-IV uebernimmt Todesfaelle
--                   ausserhalb des Krankenhauses bis ein Jahr nach der letzten
--                   Krankenhaus- oder ED-Entlassung (Johnson et al. 2024, Release
--                   Notes v3.0). Weil MIMIC mit Uhrzeiten zensiert und diese Sicht
--                   mit Datumsangaben rechnet, liegt der groesste beobachtete Abstand
--                   bei 366 Tagen (Pruefung vom 04.11.2026). Mit + 366 Tagen liegt
--                   jedes dokumentierte Sterbedatum im Beobachtungszeitraum.
--   Beobachtungszeitraum
--                   first_contact bis observation_end; er umfasst den
--                   Verlaufszeitraum (Erstkontakt- bis letzter Kontaktmonat, daraus
--                   die Zustandsfolge) und die Nachbeobachtung (nur fuer das Label).
--   observation_end das fruehere von Sterbedatum und censoring_end.
--   has_documented_death
--                   Sterbedatum vorhanden und nicht nach censoring_end (Endpunkt DEATH).
--   inconsistent_mortality
--                   Sterbedatum nur aus dem Register (kein klinischer Sterbezeitpunkt
--                   deathtime) und ein Kontakt (inkl. ICU) mindestens zwei Tage nach
--                   dem Sterbedatum. Die Pipeline schliesst diese Patienten aus.
--
-- Patienten ohne Episode haben first_contact = NULL; die Pipeline zaehlt und
-- entfernt sie im Kohortenfluss (in MIMIC-IV v3.1: 0 Patienten).
-- Alle Zeitangaben sind Datumsangaben (JJJJ-MM-TT, de-identifiziert verschoben).
-- ==============================================================================

DROP MATERIALIZED VIEW IF EXISTS mimiciv_derived.mv_patient_index;

CREATE MATERIALIZED VIEW mimiciv_derived.mv_patient_index AS

WITH spannen AS (
    SELECT
        subject_id,
        MIN(starttime)                                         AS first_contact,
        MAX(endtime) FILTER (WHERE event_type IN ('hosp', 'ed')) AS last_contact,
        MAX(endtime)                                           AS last_contact_all
    FROM mimiciv_derived.mv_patient_events
    GROUP BY subject_id
),

tod_klinisch AS (
    SELECT subject_id, MAX(deathtime) AS deathtime_max
    FROM mimiciv_hosp.admissions
    GROUP BY subject_id
),

basis AS (
    SELECT
        p.subject_id,
        p.gender,
        p.anchor_age,
        p.anchor_year_group,
        s.first_contact,
        s.last_contact,
        s.last_contact_all,
        p.dod,
        (s.last_contact + 366)                AS censoring_end,
        (t.deathtime_max IS NOT NULL)         AS has_clinical_deathtime
    FROM mimiciv_hosp.patients p
    LEFT JOIN spannen s      USING (subject_id)
    LEFT JOIN tod_klinisch t USING (subject_id)
)

SELECT
    subject_id,
    gender,
    anchor_age,
    anchor_year_group,
    first_contact,
    last_contact,
    dod,
    censoring_end,
    CASE
        WHEN dod IS NOT NULL AND dod <= censoring_end THEN dod
        ELSE censoring_end
    END                                                        AS observation_end,
    COALESCE(dod IS NOT NULL AND dod <= censoring_end, FALSE)  AS has_documented_death,
    COALESCE(dod IS NOT NULL AND NOT has_clinical_deathtime
             AND (last_contact_all - dod) >= 2, FALSE)         AS inconsistent_mortality
FROM basis;

CREATE UNIQUE INDEX ix_mv_index_subject
    ON mimiciv_derived.mv_patient_index (subject_id);
