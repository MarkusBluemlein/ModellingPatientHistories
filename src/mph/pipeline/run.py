# =======================
# Programm: run.py
# Datum: 20261107-1100
# Thema: Orchestrierung der Modellbildung (Bestand, Aufbereitung, Split, CV, finales Training, finaler Test,
#        Laengen-Referenzregel als Vergleichsmassstab)
# Annahmen: Artefakte in params.daten_pfad/params.ausgabe_pfad; Dateinamen und Pfade in mph.pipeline.artifacts.
# =======================
"""Orchestrierung (pipeline) der Verarbeitungsschritte gemaess Architektur v20.

Datenfluss der Modellbildung:
Extraktion -> Bestand (Ausschluesse) -> Aufbereitung -> Vorbereitung (Labeling + einmaliger, persistierter
Dev/Test-Split) -> Kreuzvalidierung auf Dev -> Finales Training auf ganz Dev
(Modell-JSON).

Laengen-Referenzregel (Zusatzanalyse O-B): Parallel zum Klassifikator durchlaeuft eine Regel,
die nur die Folgenlaenge T kennt, dieselbe Kreuzvalidierung (dieselben Faltungen) und wird auf
ganz Dev angepasst (laengenregel.json). Der finale Test wendet beide genau einmal an und
schreibt zusaetzlich den Vergleich (test_vergleich.csv).

Der finale Test ist kein Teil des Standardlaufs: er ist ein eigener, ausdruecklicher
Aufruf und ueberschreibt ein vorhandenes Testergebnis nicht ohne Bestaetigung.
Die Sequenzen enden bereits in der Aufbereitung am letzten Kontakt; Training und
Bewertung verwenden sie unveraendert. Jeder Ausschluss von der Datenbasis bis zu Dev und
Test wird im Kohortenfluss (kohortenfluss.csv) gezaehlt.

Zu Beginn der Modellbildung und des finalen Tests wird der Parameter-Schnappschuss des
Experiments angelegt bzw. geprueft (artifacts.sichere_parameter). Fehlt ein benoetigtes
Artefakt, meldet pandas den fehlenden Pfad (FileNotFoundError); die Aufrufreihenfolge
steht in der README.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mph.config import Params
from mph.evaluation.metrics import klassifikationskennzahlen
from mph.evaluation.validation import (
    CrossValidator,
    DataSplit,
    pruefe_split_invarianten,
    train_test_split_patients,
)
from mph.io import read_parquet, write_parquet
from mph.model.classifier import MarkovLogLikelihoodClassifier
from mph.model.laengenregel import LaengenRegel
from mph.model.markov_chain import DiscreteMarkovChain
from mph.pipeline import artifacts as art
from mph.preprocessing import cohort
from mph.preprocessing.labeling import Endpoint, assign_endpoint_labels
from mph.preprocessing.sequences import build_sequences, from_frame, to_frame
from mph.preprocessing.states import State, derive_monthly_states

MODELL_FORMAT = "markov-klassifikator"   # Formatkennung des Modell-JSON (ohne Versionsnummer)
_ZUSTANDSRAUM = [z.name.lower() for z in State]   # ["no_contact", "contact"]


# --- Modell-Serialisierung -----------------------------------------------------
def save_model_json(classifier: MarkovLogLikelihoodClassifier, pfad: Path) -> Path:
    """Speichert den Markov-Ketten-Klassifikator vollstaendig als JSON (Modellformat).

    Je Klasse: Label, Name, Anfangsverteilung pi und Uebergangsmatrix P, also genau die
    beiden Parameter der Kette. Dazu Zustandsraum und Glaettung. Die Entscheidungsregel
    (groesste Log-Likelihood, Gleichstand -> kleinstes Label) ist fest und wird nicht
    gespeichert. Enthalten sind nur aggregierte Wahrscheinlichkeiten, keine Patientendaten
    (DUA-konform).
    """
    inhalt = {
        "format": MODELL_FORMAT,
        "zustandsraum": _ZUSTANDSRAUM,
        "glaettung_alpha": classifier.alpha,
        "klassen": [
            {
                "label": int(k),
                "name": Endpoint(k).name.lower(),
                "anfangsverteilung": classifier.ketten[k].anfangsverteilung.tolist(),
                "uebergangsmatrix": classifier.ketten[k].uebergangsmatrix.tolist(),
            }
            for k in classifier.klassen
        ],
    }
    pfad = Path(pfad)
    pfad.parent.mkdir(parents=True, exist_ok=True)
    pfad.write_text(json.dumps(inhalt, indent=2, ensure_ascii=False), encoding="utf-8")
    return pfad


def _pruefe_verteilung(werte: np.ndarray, bezeichnung: str) -> None:
    """Prueft einen Wahrscheinlichkeitsvektor: endlich, nicht negativ, Summe 1."""
    if not np.isfinite(werte).all() or (werte < 0).any():
        raise ValueError(f"{bezeichnung}: Werte muessen endlich und >= 0 sein.")
    if not np.isclose(werte.sum(), 1.0):
        raise ValueError(f"{bezeichnung}: Summe {werte.sum():.6f} != 1.")


def _validiere_modell_json(inhalt: dict) -> None:
    """Strenge Validierung des Modell-JSON (Modellformat, Kennung MODELL_FORMAT).

    Prueft Format, Zustandsraum, mindestens zwei eindeutige Klassen und je Klasse:
    Anfangsverteilung (Laenge 2, Summe 1) und Uebergangsmatrix (2 x 2, Zeilensummen 1).

    Raises:
        ValueError: bei jeder verletzten Invariante.
    """
    if inhalt.get("format") != MODELL_FORMAT:
        raise ValueError(f"Unerwartetes Modell-Format: {inhalt.get('format')!r}")
    if inhalt.get("zustandsraum") != _ZUSTANDSRAUM:
        raise ValueError(f"Zustandsraum weicht ab (erwartet {_ZUSTANDSRAUM}).")
    klassen = inhalt.get("klassen", [])
    labels = [k.get("label") for k in klassen]
    if len(klassen) < 2 or len(set(labels)) != len(labels):
        raise ValueError("Modell braucht mindestens zwei Klassen mit eindeutigem Label.")
    n = len(_ZUSTANDSRAUM)
    for k in klassen:
        name = f"Klasse {k.get('label')}"
        pi = np.array(k["anfangsverteilung"], dtype=float)
        if pi.shape != (n,):
            raise ValueError(f"{name}: Anfangsverteilung hat Form {pi.shape} != ({n},).")
        _pruefe_verteilung(pi, f"{name}, Anfangsverteilung")
        matrix = np.array(k["uebergangsmatrix"], dtype=float)
        if matrix.shape != (n, n):
            raise ValueError(f"{name}: Matrixform {matrix.shape} != ({n}, {n}).")
        for i in range(n):
            _pruefe_verteilung(matrix[i], f"{name}, Zeile {_ZUSTANDSRAUM[i]}")


def load_model_json(pfad: Path) -> MarkovLogLikelihoodClassifier:
    """Rekonstruiert den freigegebenen Klassifikator aus dem Modell-JSON (ohne fit)."""
    inhalt = json.loads(Path(pfad).read_text(encoding="utf-8"))
    _validiere_modell_json(inhalt)
    modell = MarkovLogLikelihoodClassifier(alpha=float(inhalt["glaettung_alpha"]))
    for k in sorted(inhalt["klassen"], key=lambda eintrag: eintrag["label"]):
        kette = DiscreteMarkovChain(modell.alpha)
        kette.anfangsverteilung = np.array(k["anfangsverteilung"], dtype=float)
        kette.uebergangsmatrix = np.array(k["uebergangsmatrix"], dtype=float)
        modell.klassen.append(int(k["label"]))
        modell.ketten[int(k["label"])] = kette
    return modell


# --- Einzelschritte des Datenflusses -------------------------------------------
def run_extraction(params: Params, quelle) -> None:
    """Laedt die Sichten nach Python und schreibt patient_index/events als Parquet."""
    write_parquet(quelle.load_patient_index(), art.pfad_daten(params, art.PATIENT_INDEX))
    write_parquet(quelle.load_patient_events(), art.pfad_daten(params, art.PATIENT_EVENTS))


def run_preprocessing(params: Params) -> None:
    """Bestand und Aufbereitung: Ausschluesse, Monatszustaende, Sequenzen, Kohortenfluss.

    Schliesst Patienten ohne Krankenhaus- oder Notaufnahmekontakt und Patienten mit
    inkonsistenter Mortalitaet aus (cohort.bilde_bestand). Jede Sequenz reicht vom
    Erstkontakt- bis zum letzten Kontaktmonat; der Kohortenfilter verlangt mindestens
    langlaufend_min Monatszustaende. Schreibt sequences.parquet und kohortenfluss.csv
    (Schritte 0 bis 5).
    """
    index = read_parquet(art.pfad_daten(params, art.PATIENT_INDEX))
    events = read_parquet(art.pfad_daten(params, art.PATIENT_EVENTS))
    index_bestand, events_bestand, zeilen = cohort.bilde_bestand(index, events)

    monats_zustaende = derive_monthly_states(events_bestand, index_bestand)
    laengen = monats_zustaende.groupby("subject_id").size()
    tod_je_id = index_bestand.set_index("subject_id")["has_documented_death"]
    zeilen += cohort.zeilen_kohortenfilter(laengen, tod_je_id, params.langlaufend_min)

    sequenzen = build_sequences(monats_zustaende, params.langlaufend_min)
    write_parquet(to_frame(sequenzen), art.pfad_daten(params, art.SEQUENCES))
    _schreibe_kohortenfluss(params, zeilen)


def bilde_split(params: Params) -> DataSplit:
    """Vorbereitung: Labeling + einmaliger, stratifizierter, persistierter Dev/Test-Split."""
    index = read_parquet(art.pfad_daten(params, art.PATIENT_INDEX))
    sequenzen = from_frame(read_parquet(art.pfad_daten(params, art.SEQUENCES)))
    label_je_id = assign_endpoint_labels(index)
    labels = [label_je_id[s.subject_id] for s in sequenzen]
    split = train_test_split_patients(sequenzen, labels, params.test_anteil, params.seed)
    _schreibe_split_zuordnung(params, split)
    _ergaenze_kohortenfluss_split(params, split)
    return split


def lade_split(params: Params) -> DataSplit:
    """Laedt den einmalig gebildeten Split und erzwingt seine Invarianten."""
    zuordnung = read_parquet(art.pfad_daten(params, art.SPLIT_ZUORDNUNG))
    sequenzen = from_frame(read_parquet(art.pfad_daten(params, art.SEQUENCES)))
    label_je_id = assign_endpoint_labels(read_parquet(art.pfad_daten(params, art.PATIENT_INDEX)))
    pruefe_split_invarianten(zuordnung, label_je_id)
    gruppe_je_id = dict(zip(zuordnung["subject_id"], zuordnung["gruppe"]))
    teile = {"dev": ([], []), "test": ([], [])}
    for s in sequenzen:
        gruppe = gruppe_je_id.get(s.subject_id)
        if gruppe in teile:
            teile[gruppe][0].append(s)
            teile[gruppe][1].append(label_je_id[s.subject_id])
    return DataSplit(dev_sequences=teile["dev"][0], test_sequences=teile["test"][0],
                     dev_labels=teile["dev"][1], test_labels=teile["test"][1])


def _neues_modell(params: Params) -> MarkovLogLikelihoodClassifier:
    """Unangepasster Klassifikator mit den Parametern des Laufs."""
    return MarkovLogLikelihoodClassifier(alpha=params.glaettung_alpha)


def run_evaluation(params: Params, split: DataSplit | None = None) -> pd.DataFrame:
    """Evaluation: k-fache Kreuzvalidierung auf Dev -> cv_kennzahlen.csv."""
    split = split if split is not None else lade_split(params)
    ergebnis = CrossValidator(params.n_splits, params.seed).evaluate(
        _neues_modell(params), split.dev_sequences, split.dev_labels)
    art.verzeichnis_ausgabe(params).mkdir(parents=True, exist_ok=True)
    ergebnis.to_csv(art.pfad_ausgabe(params, art.CV_KENNZAHLEN), index=False)
    return ergebnis


def run_final_training(params: Params,
                       split: DataSplit | None = None) -> MarkovLogLikelihoodClassifier:
    """Finales Training auf ganz Dev; speichert das Modell-JSON."""
    split = split if split is not None else lade_split(params)
    modell = _neues_modell(params).fit(split.dev_sequences, split.dev_labels)
    save_model_json(modell, art.pfad_ausgabe(params, art.MODELL_JSON))
    return modell


def run_evaluation_laengenregel(params: Params, split: DataSplit | None = None) -> pd.DataFrame:
    """Kreuzvalidierung der Laengen-Referenzregel auf Dev -> cv_kennzahlen_laengenregel.csv.

    Dieselben Faltungen wie beim Klassifikator (gleicher Seed, gleiche Faltungszahl); Schwelle
    und Richtung werden in jeder Faltung nur auf deren Trainingsteil gewaehlt.
    """
    split = split if split is not None else lade_split(params)
    ergebnis = CrossValidator(params.n_splits, params.seed).evaluate(
        LaengenRegel(), split.dev_sequences, split.dev_labels)
    art.verzeichnis_ausgabe(params).mkdir(parents=True, exist_ok=True)
    ergebnis.to_csv(art.pfad_ausgabe(params, art.CV_KENNZAHLEN_LAENGENREGEL), index=False)
    return ergebnis


def run_laengenregel_training(params: Params, split: DataSplit | None = None) -> LaengenRegel:
    """Passt die Laengen-Referenzregel auf ganz Dev an und speichert sie (laengenregel.json)."""
    split = split if split is not None else lade_split(params)
    regel = LaengenRegel().fit(split.dev_sequences, split.dev_labels)
    regel.speichern(art.pfad_ausgabe(params, art.LAENGENREGEL_JSON))
    return regel


def _vergleichszeile(verfahren: str, werte: dict) -> dict:
    """Eine Zeile der Vergleichstabelle (balanced accuracy mit Intervall und Kernkennzahlen)."""
    return {"verfahren": verfahren,
            "balanced_accuracy": werte["balanced_accuracy"],
            "ci_unten": werte["balanced_accuracy_ci_unten"],
            "ci_oben": werte["balanced_accuracy_ci_oben"],
            "recall": werte["recall"], "spezifitaet": werte["spezifitaet"],
            "precision": werte["precision"], "accuracy": werte["accuracy"]}


def run_final_test(params: Params, split: DataSplit | None = None,
                   modell: MarkovLogLikelihoodClassifier | None = None,
                   ueberschreiben: bool = False) -> pd.DataFrame:
    """Finaler Test: freigegebenes Modell einmalig auf dem Test (20 %) -> test_kennzahlen.csv.

    Der Test trainiert nicht, sondern laedt das Modell-JSON. Der Bericht (Langformat
    kennzahl/wert) enthaelt die Konfusionsmatrix, Accuracy, Precision, Recall, Spezifitaet,
    F1, balanced accuracy, die Klassenzahlen, die No-Information-Rate und n_unentscheidbar.
    Im selben, geschuetzten Schritt wird die auf Dev festgelegte Laengen-Referenzregel
    (laengenregel.json) einmal angewandt (test_kennzahlen_laengenregel.csv); test_vergleich.csv
    stellt Klassifikator, Laengenregel und die Regel ohne Information (immer die haeufigere
    Klasse; balanced accuracy 0,5) nebeneinander. Vorher wird der Parameter-Schnappschuss des
    Experiments geprueft.

    Raises:
        FileExistsError: wenn bereits ein Testergebnis existiert und ueberschreiben=False.
        RuntimeError: wenn die Parameter vom Schnappschuss des Experiments abweichen.
    """
    art.sichere_parameter(params)
    ziel = art.pfad_ausgabe(params, art.TEST_KENNZAHLEN)
    if ziel.exists() and not ueberschreiben:
        raise FileExistsError(
            f"Testergebnis {ziel} existiert bereits. Der finale Test laeuft nur einmal; "
            f"zum bewussten Wiederholen ueberschreiben=True (CLI: --force) setzen.")
    if modell is None:
        modell = load_model_json(art.pfad_ausgabe(params, art.MODELL_JSON))
    regel = LaengenRegel.laden(art.pfad_ausgabe(params, art.LAENGENREGEL_JSON))
    split = split if split is not None else lade_split(params)
    y_wahr = [int(y) for y in split.test_labels]

    werte = klassifikationskennzahlen(y_wahr, modell.predict(split.test_sequences))
    werte["n_unentscheidbar"] = int(modell.n_unentscheidbar)
    werte_regel = klassifikationskennzahlen(y_wahr, regel.predict(split.test_sequences))
    haeufigere = int(werte["n_death"] > werte["n_no_death"])
    werte_ohne = klassifikationskennzahlen(y_wahr, np.full(len(y_wahr), haeufigere))

    art.verzeichnis_ausgabe(params).mkdir(parents=True, exist_ok=True)
    bericht = pd.DataFrame({"kennzahl": list(werte), "wert": list(werte.values())})
    bericht.to_csv(ziel, index=False)
    pd.DataFrame({"kennzahl": list(werte_regel), "wert": list(werte_regel.values())}).to_csv(
        art.pfad_ausgabe(params, art.TEST_KENNZAHLEN_LAENGENREGEL), index=False)
    pd.DataFrame([_vergleichszeile("markov_ketten_klassifikator", werte),
                  _vergleichszeile("laengenregel", werte_regel),
                  _vergleichszeile("ohne_information", werte_ohne)]).to_csv(
        art.pfad_ausgabe(params, art.TEST_VERGLEICH), index=False)
    return bericht


# --- Zusammengesetzter Einstiegspunkt -------------------------------------------
def run_model_building(params: Params, quelle=None) -> MarkovLogLikelihoodClassifier:
    """Modellbildung ohne finalen Test: (Extraktion) -> Aufbereitung -> Split -> CV -> Training.

    Legt zuerst den Parameter-Schnappschuss an bzw. prueft ihn (ein Experiment = ein
    Parametersatz). Die Laengen-Referenzregel wird mit denselben Faltungen kreuzvalidiert und
    auf ganz Dev festgelegt, damit sie vor dem finalen Test feststeht.
    """
    art.sichere_parameter(params)
    if quelle is not None:
        run_extraction(params, quelle)
    run_preprocessing(params)
    split = bilde_split(params)
    run_evaluation(params, split)
    run_evaluation_laengenregel(params, split)
    run_laengenregel_training(params, split)
    return run_final_training(params, split)


# --- interne Helfer ------------------------------------------------------------
def _schreibe_split_zuordnung(params: Params, split: DataSplit) -> Path:
    """Legt die Zuordnung subject_id -> dev/test als Parquet ab (Audit/Reproduktion)."""
    zeilen = [{"subject_id": s.subject_id, "gruppe": "dev"} for s in split.dev_sequences]
    zeilen += [{"subject_id": s.subject_id, "gruppe": "test"} for s in split.test_sequences]
    return write_parquet(pd.DataFrame(zeilen, columns=["subject_id", "gruppe"]),
                         art.pfad_daten(params, art.SPLIT_ZUORDNUNG))


def _schreibe_kohortenfluss(params: Params, zeilen: list[dict]) -> Path:
    """Schreibt den Kohortenfluss (nur aggregierte Zahlen) nach output/<exp>/."""
    art.verzeichnis_ausgabe(params).mkdir(parents=True, exist_ok=True)
    ziel = art.pfad_ausgabe(params, art.KOHORTENFLUSS)
    cohort.als_tabelle(zeilen).to_csv(ziel, index=False)
    return ziel


def _ergaenze_kohortenfluss_split(params: Params, split: DataSplit) -> Path:
    """Haengt Dev und Test (Schritt 6) an den Kohortenfluss an; vorhandene Zeilen 6 werden ersetzt."""
    ziel = art.pfad_ausgabe(params, art.KOHORTENFLUSS)
    vorhanden = (pd.read_csv(ziel, dtype={"schritt": str}).to_dict("records")
                 if ziel.exists() else [])
    zeilen = [z for z in vorhanden if not str(z["schritt"]).startswith("6")]
    zeilen += cohort.zeilen_split(split.dev_labels, split.test_labels)
    return _schreibe_kohortenfluss(params, zeilen)
