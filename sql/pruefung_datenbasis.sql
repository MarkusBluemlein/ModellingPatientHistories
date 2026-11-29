-- ==============================================================================
-- Skript:       pruefung_datenbasis.sql
-- Datum:        2026-11-05
-- Thema:        Pruefung der materialisierten Sichten (nur Lesen, nur Aggregate)
--
-- Inhalt:
-- Kontrolliert nach create_patients_events.sql und create_patients_index.sql,
-- dass die Sichten vollstaendig sind, die Zensierung mit MIMIC-IV uebereinstimmt
-- und die Rohdaten keine unbehandelten Zeitfehler enthalten. Erwartete Werte fuer
-- MIMIC-IV v3.1 (Pruefung vom 04.11.2026) stehen in den Kommentaren.
-- Den vollstaendigen Kohortenfluss bis zur Kohorte schreibt die Pipeline
-- (output/<exp>/kohortenfluss.csv).
-- ==============================================================================

-- P1 Vollstaendigkeit und Endpunkte
SELECT 'Patienten in patients'                    AS kennzahl, COUNT(*) AS anzahl FROM mimiciv_hosp.patients   -- 364.627
UNION ALL
SELECT 'Zeilen in mv_patient_index', COUNT(*) FROM mimiciv_derived.mv_patient_index                          -- 364.627
UNION ALL
SELECT 'ohne Episode (first_contact leer)', COUNT(*) FROM mimiciv_derived.mv_patient_index
WHERE first_contact IS NULL                                                                                  -- 0
UNION ALL
SELECT 'inkonsistente Mortalitaet', COUNT(*) FROM mimiciv_derived.mv_patient_index
WHERE inconsistent_mortality                                                                                 -- 47
UNION ALL
SELECT 'mit Sterbedatum', COUNT(*) FROM mimiciv_derived.mv_patient_index WHERE dod IS NOT NULL               -- 38.301
UNION ALL
SELECT 'DEATH (has_documented_death)', COUNT(*) FROM mimiciv_derived.mv_patient_index
WHERE has_documented_death                                                                                   -- 38.301
UNION ALL
SELECT 'Sterbedatum nach censoring_end', COUNT(*) FROM mimiciv_derived.mv_patient_index
WHERE dod > censoring_end                                                                                    -- 0
UNION ALL
SELECT 'groesster Abstand Sterbedatum - letzter Kontakt (Tage)', MAX(dod - last_contact)
FROM mimiciv_derived.mv_patient_index                                                                        -- 366
UNION ALL
SELECT 'Episoden in mv_patient_events', COUNT(*) FROM mimiciv_derived.mv_patient_events
UNION ALL
SELECT 'Episoden mit Ende vor Beginn', COUNT(*) FROM mimiciv_derived.mv_patient_events
WHERE endtime < starttime;                                                                                   -- 0

-- P2 Episoden je Art
SELECT event_type, COUNT(*) AS episoden, COUNT(DISTINCT subject_id) AS patienten
FROM mimiciv_derived.mv_patient_events
GROUP BY event_type
ORDER BY event_type;

-- P3 Zeitfehler in den Quelltabellen (durch die Robustheitsregel abgefangen)
SELECT 'admissions mit dischtime < admittime' AS pruefung, COUNT(*) AS anzahl
FROM mimiciv_hosp.admissions WHERE dischtime < admittime                                                     -- 175
UNION ALL
SELECT 'transfers ED mit outtime < intime', COUNT(*)
FROM mimiciv_hosp.transfers WHERE LOWER(eventtype) = 'ed' AND outtime < intime                               -- 8
UNION ALL
SELECT 'transfers ED ohne outtime', COUNT(*)
FROM mimiciv_hosp.transfers WHERE LOWER(eventtype) = 'ed' AND outtime IS NULL;                               -- 9
