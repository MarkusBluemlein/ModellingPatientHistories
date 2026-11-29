-- ==============================================================================
-- Skript:       abdeckung_notaufnahme.sql
-- Datum:        2026-11-07
-- Thema:        Daten fuer die Abbildung „ED coverage by anchor year group“
--
-- Inhalt:
-- Zaehlt je anchor_year_group die Notaufnahmeeintraege in mimiciv_ed.edstays
-- (MIMIC-IV-ED, 2011-2019) und in mimiciv_hosp.transfers (eventtype 'ED',
-- MIMIC-IV, 2008-2022). Die Gruppe ist die Ankerjahresgruppe des Patienten und
-- ordnet einzelne Aufenthalte daher nur naeherungsweise einem Zeitraum zu.
-- Das Skript liest nur und liefert ausschliesslich aggregierte Zahlen (DUA).
--
-- Ausfuehrung: in der MIMIC-Datenbank; Ergebnis als CSV speichern unter
--   output/<exp>/abdeckung_notaufnahme.csv
-- (TablePlus: Ergebnis markieren, Rechtsklick > Export bzw. Kopieren als CSV;
--  psql: \copy (<Abfrage>) TO 'output/<exp>/abdeckung_notaufnahme.csv' CSV HEADER)
-- Die Abbildung erzeugt mph.viz.plots.plot_abdeckung_notaufnahme
-- (Notebook datenanalyse.ipynb, Abschnitt L).
-- ==============================================================================

WITH ed_edstays AS (
    SELECT p.anchor_year_group, COUNT(*) AS anzahl
    FROM mimiciv_ed.edstays e
    JOIN mimiciv_hosp.patients p USING (subject_id)
    GROUP BY p.anchor_year_group
),
ed_transfers AS (
    SELECT p.anchor_year_group, COUNT(*) AS anzahl
    FROM mimiciv_hosp.transfers t
    JOIN mimiciv_hosp.patients p USING (subject_id)
    WHERE LOWER(t.eventtype) = 'ed'
    GROUP BY p.anchor_year_group
),
gruppen AS (
    SELECT anchor_year_group, COUNT(*) AS patienten
    FROM mimiciv_hosp.patients
    GROUP BY anchor_year_group
)
SELECT g.anchor_year_group,
       g.patienten,
       COALESCE(s.anzahl, 0) AS ed_edstays,
       COALESCE(t.anzahl, 0) AS ed_transfers
FROM gruppen g
LEFT JOIN ed_edstays s   USING (anchor_year_group)
LEFT JOIN ed_transfers t USING (anchor_year_group)
ORDER BY g.anchor_year_group;
