# Modelling Long-Term Patient Histories With MIMIC-IV

**Markov-Ketten-Klassifikator für monatliche Patientenverläufe aus MIMIC-IV** – Code zur Masterarbeit
„Modelling Long-Term Patient Histories With MIMIC-IV“ (Master Data Science). Version 1.0.0.

*English summary: This repository contains the code of a master's thesis. Monthly patient histories
(states “contact” / “no contact” with the hospital) are derived from MIMIC-IV v3.1. One discrete-time
Markov chain is estimated per outcome (“death” = death documented in the observation period,
“no death”); a history is assigned to the outcome whose chain gives the higher log-likelihood.
On the held-out test set the classifier reaches a balanced accuracy of 0.666 (95% interval 0.659 to
0.674); a reference rule that knows only the sequence length reaches 0.547. MIMIC-IV data are not included.*

## Status

Archivierte Referenzfassung zur Masterarbeit (Version 1.0.0, Tag `v1.0`). Das Repository ist
schreibgeschützt; es wird nicht weiterentwickelt, Beiträge (Issues, Pull Requests) sind nicht
vorgesehen. Die Ausführung setzt einen eigenen PhysioNet-Zugang zu MIMIC-IV voraus (siehe „Daten und
Datenschutz“). Das in der Analyse berechnete Modell ist nicht enthalten; die App nutzt ein
Beispielmodell mit fiktiven Werten. Die Masterarbeit und die Abschlusspräsentation liegen als PDF in
`thesis/`, die Systemdokumentation (deutsch und englisch) als PDF in `docs/`.

*Status: archived reference implementation of the master's thesis (version 1.0.0, tag `v1.0`). The
repository is read-only and will not be developed further; contributions (issues, pull requests) are
not accepted. Running the code requires your own PhysioNet access to MIMIC-IV. The model computed in
the analysis is not included; the app uses an example model with fictitious values. The thesis and the final
presentation (in German) are available as PDFs in `thesis/`, the system documentation (German and
English) as PDFs in `docs/`.*

## Methode in Kürze

- **Datenbasis:** Krankenhausaufnahmen (`hosp.admissions`), Intensivaufenthalte (`icu.icustays`) und
  Notaufnahmeaufenthalte (`hosp.transfers`, eventtype ED) aus MIMIC-IV v3.1, Zeitraum 2008–2022.
  Die Notaufnahme stammt aus `transfers`, weil `ed.edstays` (MIMIC-IV-ED) nur 2011–2019 abdeckt.
- **Zustände:** je Monat *CONTACT* (mindestens ein erfasster Kontakt) oder *NO_CONTACT* (kein
  erfasster Kontakt); jede Folge reicht vom Erstkontakt- bis zum letzten Kontaktmonat
  (Verlaufszeitraum). Die Zustände sind Datenzustände, keine medizinischen Diagnosen.
- **Endpunkte:** *DEATH* (Sterbedatum im Beobachtungszeitraum dokumentiert) oder *NO_DEATH*. Der
  Beobachtungszeitraum reicht vom ersten Kontakt bis zum Sterbetag bzw. bis `censoring_end` =
  letzter Krankenhaus- oder Notaufnahmekontakt + 366 Tage (Zensierung der Sterbedaten in MIMIC-IV).
- **Kohorte:** alle Patienten mit Kontakt, ohne inkonsistente Mortalität (Sterbedatum nur aus dem
  Register, ohne klinischen Sterbezeitpunkt, und ein erfasster Aufenthalt endet mindestens zwei Tage
  danach), mit mindestens drei Monatszuständen. Jeder Schritt steht in `kohortenfluss.csv`.
- **Modell:** je Endpunkt eine zeit-diskrete, zeithomogene Markov-Kette erster Ordnung mit
  Anfangsverteilung π und Übergangsmatrix P, geschätzt per Maximum-Likelihood.
- **Entscheidung:** Log-Likelihood-Quotient Λ(x) = ℓ_DEATH(x) − ℓ_NO_DEATH(x); Λ > 0 ⇒ DEATH.
- **Evaluation:** stratifizierter Dev/Test-Split 80/20, 4-fache Kreuzvalidierung auf Dev, einmaliger
  finaler Test; Konfusionsmatrix, Accuracy, Precision, Recall, Spezifität, F1, balanced accuracy mit
  95-%-Intervall, No-Information-Rate.
- **Vergleichsmaßstäbe:** die Regel ohne Information (immer die häufigere Klasse; balanced accuracy 0,5)
  und eine Längen-Referenzregel, die nur die Folgenlänge T kennt („DEATH, wenn T ≤ t*“ bzw. „> t*“;
  Schwelle und Richtung allein auf Dev gewählt, dieselben Faltungen, einmal auf Test angewandt). Der
  Abstand zur Längenregel zeigt, was die Kontaktabfolge über die Länge hinaus beiträgt.

### Begriffe in Text und Code

| Masterarbeit (deutsch) | Code, CSV, Modell-JSON | Abbildungen (englisch) |
|---|---|---|
| Kontakt (Monat mit Krankenhauskontakt) | `State.CONTACT`, `contact` | contact |
| kontaktfrei (Monat ohne Krankenhauskontakt) | `State.NO_CONTACT`, `no_contact` | no contact |
| Tod (dokumentierter Tod im Beobachtungszeitraum) | `Endpoint.DEATH`, `death` | death |
| kein Tod | `Endpoint.NO_DEATH`, `no_death` | no death |

## Ergebnisse in Kürze

Experiment `exp20261107-1` (Parameter in `data/derived/exp20261107-1/lauf_parameter.json`): In der
Kohorte von 137.719 Patienten mit mindestens drei Monatszuständen erreicht der Klassifikator auf dem
zurückgehaltenen Testteil eine balanced accuracy von 0,666 (95-%-Intervall 0,659 bis 0,674), die
Längen-Referenzregel 0,547. Einzelheiten in Kapitel 6 der Arbeit.

## Daten und Datenschutz

Die Arbeit nutzt **MIMIC-IV v3.1** (PhysioNet). Die Daten sind **nicht** Teil dieses Repositorys und
dürfen nach der PhysioNet-Nutzungsvereinbarung (Data Use Agreement) nicht weitergegeben werden. Zugang
erhält nur, wer bei PhysioNet akkreditiert ist und die Vereinbarung unterzeichnet hat:
<https://physionet.org/content/mimiciv/>. Die Nachweise des Zugangs (CITI-Zertifikat und -Bericht,
unterzeichnete Nutzungsvereinbarungen für MIMIC-IV v3.1 und MIMIC-IV-ED) liegen in `docs/`.

Datenquellen:

- Johnson, A. E. W. et al. (2024): MIMIC-IV (Version 3.1). PhysioNet. https://doi.org/10.13026/kpb9-mt58
- Johnson, A. E. W. et al. (2023): MIMIC-IV, a freely accessible electronic health record dataset.
  *Scientific Data* 10, 1. https://doi.org/10.1038/s41597-022-01899-x
- Johnson, A. E. W. et al. (2023): MIMIC-IV-ED (Version 2.2). PhysioNet. https://doi.org/10.13026/5ntk-km72
  – nur für die Auswertung zur Abdeckung der Notaufnahme (`sql/abdeckung_notaufnahme.sql`)
- Goldberger, A. L. et al. (2000): PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23),
  e215–e220. https://doi.org/10.1161/01.CIR.101.23.e215
- Johnson, A. E. W. et al. (2025): MIT-LCP/mimic-code (Release 3.0.1). Zenodo.
  https://doi.org/10.5281/zenodo.15272720 – Skripte zum Aufbau der lokalen Datenbank

Im Repository liegen ausschließlich Code, SQL-Definitionen, eine Schema-Beschreibung
(`data/mymimic.json`), Parameter-Schnappschüsse der Experimente und die Demonstrations-App mit einem Beispielmodell
(fiktive Werte). Das in der Hauptanalyse berechnete Modell bleibt lokal und ist nicht Teil des Repositorys.

## Struktur

| Ordner | Inhalt |
|---|---|
| `sql/` | Sichten `mv_patient_events` und `mv_patient_index`, Prüfung der Datenbasis, Daten zur Abdeckung der Notaufnahme |
| `src/mph/` | Python-Paket: Datenzugriff, Bestand und Kohortenfluss, Aufbereitung, Modell, Evaluation, Pipeline |
| `tests/` | pytest-Tests (nur synthetische Daten) |
| `notebooks/` | Datenanalyse, Visualisierung der Verläufe, Datenbanktest (ohne Ausgaben) |
| `data/` | Schema-Beschreibung; lokale Artefakte je Experiment (nur Parameter-Schnappschüsse versioniert) |
| `output/` | Ergebnisse je Experiment: Kennzahlen, Kohortenfluss, Abbildungen mit Daten; nur lokal, nicht versioniert |
| `modell/` | Ablage des berechneten Modells (π und P je Klasse, JSON); nur lokal, nicht versioniert |
| `app/` | Demonstrations-App im Browser mit Beispielmodell (siehe `app/README.md`) |
| `docs/` | Versionsliste der Umgebung (`umgebung.yml`), Systemdokumentation als PDF (deutsch und englisch), Nachweise des Zugangs (CITI, Data Use Agreements) |
| `thesis/` | Masterarbeit und Abschlusspräsentation (PDF) |

## Installation

Voraussetzungen: macOS oder Linux, Conda (z. B. Miniforge), lokale PostgreSQL mit MIMIC-IV v3.1.

```bash
conda env create -f environment.yml
conda activate thesis
nbstripout --install --attributes .gitattributes   # Notebooks ohne Ausgaben committen
cp .env.example .env                               # Zugangsdaten zur lokalen Datenbank eintragen
pytest -q                                          # alle Tests müssen grün sein
```

In der MIMIC-IV-Datenbank (Schema `mimiciv_derived` muss existieren) nacheinander ausführen:
`sql/create_patients_events.sql`, `sql/create_patients_index.sql`, danach zur Kontrolle
`sql/pruefung_datenbasis.sql`.

## Nutzung

Parameter stehen in `params.json`. Jeder Lauf mit `--extract` legt ein Experiment
`exp<JJJJMMTT>-<n>` unter `data/derived/` und `output/` an; je Experiment gilt genau ein Parametersatz
(`lauf_parameter.json`).

```bash
python -m mph.pipeline --extract      # Extraktion, Bestand, Aufbereitung, Split, Kreuzvalidierung,
                                      # finales Training, Laengen-Referenzregel auf Dev
python -m mph.pipeline --test         # einmaliger finaler Test inkl. Laengenregel und Vergleich
                                      # (test_vergleich.csv; Wiederholung nur mit --force)
```

Ein bestimmtes Experiment wählt `--exp exp<JJJJMMTT>-<n>` (Standard: das jüngste).

Datenanalyse, Ketten je Klasse, Verteilung von Λ, Folgenlängen je Klasse, Längen-Referenzregel,
Kohortenfluss und Abdeckung der Notaufnahme: `notebooks/datenanalyse.ipynb`; exemplarische Verlaufsgrafik:
`notebooks/visualisierung_patientenverlaeufe.ipynb`. In beiden Notebooks legt die Zelle `EXP_ID`
das Experiment fest. Die Abbildungen werden mit englischer Beschriftung als PNG und PDF (mit den
Daten als CSV) unter `output/<exp>/` abgelegt.

## Lizenz

Code: MIT-Lizenz (siehe `LICENSE`). MIMIC-IV und PhysioNet-Bestandteile unterliegen eigenen
Nutzungsbedingungen. Die PDFs der Masterarbeit und der Abschlusspräsentation in `thesis/` sind von
der MIT-Lizenz ausgenommen: © 2026 Markus Blümlein, alle Rechte vorbehalten.

*The PDFs of the thesis and the final presentation in `thesis/` are not covered by the MIT License: © 2026 Markus Blümlein, all rights reserved.*

## Zitation

Blümlein, M. S. (2026): *Modelling Long-Term Patient Histories With MIMIC-IV*. Masterarbeit, Studiengang Data Science (M.Sc.), Hochschule Coburg.
