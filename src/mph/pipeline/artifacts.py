# =======================
# Programm: artifacts.py
# Datum: 20261107-1100
# Thema: Artefaktnamen, Pfad-Helfer je Experiment, Parameter-Schnappschuss
# Annahmen: params.daten_pfad und params.ausgabe_pfad gesetzt; exp_id von der CLI vergeben.
# =======================
"""Artefakte der Pipeline: Dateinamen, Pfade je Experiment und Parameter-Schnappschuss.

Experiment-Ebene: Alle Artefakte liegen in einem Experiment-Unterordner
exp<JJJJMMTT>-<n> (params.exp_id) unterhalb von daten_pfad bzw. ausgabe_pfad. Ist
exp_id leer, wird direkt das Basisverzeichnis verwendet.

Parameter-Schnappschuss: Zu Beginn der Modellbildung wird der vollstaendige
Parametersatz als lauf_parameter.json im Experimentordner abgelegt. Existiert die Datei
bereits mit anderen Werten, bricht der Lauf ab. Damit gilt die Regel "ein Experiment =
ein Parametersatz"; eine Parametervariante braucht ein neues Experiment
(python -m mph.pipeline --extract).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:                     # nur fuer Typpruefung; kein Laufzeit-Import
    from mph.config import Params

# --- Artefakte in data/derived/<exp>/ (Zwischenergebnisse) ----------------------
PATIENT_INDEX = "patient_index.parquet"
PATIENT_EVENTS = "patient_events.parquet"
SEQUENCES = "sequences.parquet"
SPLIT_ZUORDNUNG = "split_zuordnung.parquet"   # subject_id -> dev/test (Audit)
LAUF_PARAMETER = "lauf_parameter.json"        # Parameter-Schnappschuss des Experiments

# --- Artefakte in output/<exp>/ (Ergebnisse) ------------------------------------
MODELL_JSON = "markov_klassifikator.json"
CV_KENNZAHLEN = "cv_kennzahlen.csv"
TEST_KENNZAHLEN = "test_kennzahlen.csv"
KENNZAHLEN = "datenanalyse_kennzahlen.csv"
KOHORTENFLUSS = "kohortenfluss.csv"           # Schritte von MIMIC-IV gesamt bis Dev/Test (Abb. Kohortenfluss)
LAENGEN_JE_KLASSE = "laengen_je_klasse.csv"   # Folgenlaenge und Kenngroessen je Klasse, Dev
ABDECKUNG_NOTAUFNAHME = "abdeckung_notaufnahme.csv"   # Ergebnis von sql/abdeckung_notaufnahme.sql
KETTEN_JE_KLASSE = "ketten_je_klasse.csv"     # pi, P und Zaehlungen je Klasse (Abschn. 6.3)
LAMBDA_JE_KLASSE = "lambda_je_klasse.csv"     # Lambda-Kennzahlen je Klasse, Test (Abschn. 6.4)
# Laengen-Referenzregel (Zusatzanalyse O-B, Vergleichsmassstab nur ueber die Folgenlaenge T)
LAENGENREGEL_JSON = "laengenregel.json"                         # Schwelle und Richtung (auf Dev gewaehlt)
CV_KENNZAHLEN_LAENGENREGEL = "cv_kennzahlen_laengenregel.csv"   # CV der Regel, dieselben Faltungen
TEST_KENNZAHLEN_LAENGENREGEL = "test_kennzahlen_laengenregel.csv"
TEST_VERGLEICH = "test_vergleich.csv"         # Klassifikator, Laengenregel, Regel ohne Information (Test)

# --- Abbildungs-Basisnamen (io.save_figure haengt .png/.pdf an) -----------------
HIST_EVENTS = "hist_events_per_patient"
HIST_STATES = "hist_states_per_patient"
HEATMAP = "heatmap_uebergaenge"
VERLAEUFE = "patientenverlaeufe"
HEATMAP_KETTEN = "heatmap_ketten_je_klasse"     # P je Klasse, gemeinsame Farbskala
HEATMAP_GEWICHTE = "heatmap_gewichte_lambda"    # ln(p_death / p_no_death)
HIST_LAMBDA = "hist_lambda_je_klasse"           # Verteilung von Lambda je Klasse (Test)
BOX_LAENGEN = "box_laengen_je_klasse"           # Folgenlaenge und Kenngroessen je Klasse (Dev)
BAR_NOTAUFNAHME = "bar_abdeckung_notaufnahme"   # ED-Eintraege je Ankerjahresgruppe


def verzeichnis_daten(params: "Params") -> Path:
    """Experiment-Verzeichnis der Zwischenartefakte (daten_pfad/<exp_id>)."""
    return Path(params.daten_pfad) / params.exp_id


def verzeichnis_ausgabe(params: "Params") -> Path:
    """Experiment-Verzeichnis der Ergebnisartefakte (ausgabe_pfad/<exp_id>)."""
    return Path(params.ausgabe_pfad) / params.exp_id


def pfad_daten(params: "Params", name: str) -> Path:
    """Vollstaendiger Pfad eines Zwischenartefakts im Experiment-Verzeichnis."""
    return verzeichnis_daten(params) / name


def pfad_ausgabe(params: "Params", name: str) -> Path:
    """Vollstaendiger Pfad eines Ergebnisartefakts im Experiment-Verzeichnis."""
    return verzeichnis_ausgabe(params) / name


def sichere_parameter(params: "Params") -> Path:
    """Legt den Parameter-Schnappschuss an oder prueft ihn gegen einen vorhandenen.

    Beim ersten Lauf eines Experiments wird lauf_parameter.json geschrieben (Parametersatz,
    exp_id, Zeitpunkt). Bei jedem weiteren Lauf im selben Experiment muss der Parametersatz
    unveraendert sein.

    Returns:
        Pfad des Schnappschusses.

    Raises:
        RuntimeError: wenn der vorhandene Schnappschuss andere Parameter enthaelt.
    """
    pfad = pfad_daten(params, LAUF_PARAMETER)
    aktuell = params.als_dict()
    if pfad.exists():
        gespeichert = json.loads(pfad.read_text(encoding="utf-8"))["parameter"]
        abweichungen = [f"{feld}: Experiment={gespeichert.get(feld)!r} != aktuell={wert!r}"
                        for feld, wert in aktuell.items() if gespeichert.get(feld) != wert]
        if abweichungen:
            raise RuntimeError(
                f"Experiment '{params.exp_id}' wurde mit anderen Parametern angelegt:\n  "
                + "\n  ".join(abweichungen)
                + "\nFuer eine Parametervariante ein neues Experiment anlegen "
                  "(python -m mph.pipeline --extract).")
        return pfad
    inhalt = {"exp_id": params.exp_id, "parameter": aktuell,
              "erzeugt_am": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    pfad.parent.mkdir(parents=True, exist_ok=True)
    pfad.write_text(json.dumps(inhalt, indent=2, ensure_ascii=False), encoding="utf-8")
    return pfad


def lade_parameter(params: "Params") -> "dict | None":
    """Liest den Parameter-Schnappschuss eines Experiments (None, wenn keiner vorliegt)."""
    pfad = pfad_daten(params, LAUF_PARAMETER)
    return json.loads(pfad.read_text(encoding="utf-8")) if pfad.exists() else None
