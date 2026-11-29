# =======================
# Programm: validation.py
# Datum: 20261010-1330
# Thema: DataSplit, Dev/Test-Split, Split-Invarianten, Kreuzvalidierung
# Annahmen: patientenweise, stratifizierte Splits; Sequenzen enden bereits am letzten Kontakt.
# =======================
"""Validierung: einmaliger Dev/Test-Split, Split-Invarianten und Kreuzvalidierung.

Alle Splits erfolgen patientenweise (eine Sequenz je Patient) und stratifiziert nach dem
Endpunkt-Label, damit kein Patient zugleich in Training und Bewertung liegt und das
Klassenverhaeltnis des Gesamtbestands in jeder Teilmenge erhalten bleibt.

Die Kreuzvalidierung liefert je Faltung die Konfusionsmatrix und die daraus abgeleiteten
Kennzahlen (metrics.klassifikationskennzahlen) sowie drei Zusammenfassungszeilen:
- "mittel"   : Mittelwert ueber die Faltungen,
- "streuung" : Standardabweichung ueber die Faltungen (Stabilitaet),
- "gesamt"   : Kennzahlen der zusammengefassten Out-of-Fold-Vorhersagen aller Faltungen
               (jede Dev-Sequenz genau einmal bewertet; Summen-Konfusionsmatrix).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from mph.evaluation.metrics import klassifikationskennzahlen
from mph.preprocessing.labeling import Endpoint
from mph.preprocessing.sequences import PatientSequence


@dataclass(frozen=True)
class DataSplit:
    """Ergebnis des einmaligen Dev/Test-Splits."""

    dev_sequences: list[PatientSequence]
    test_sequences: list[PatientSequence]
    dev_labels: list[Endpoint]
    test_labels: list[Endpoint]


def train_test_split_patients(sequenzen: list[PatientSequence], labels: list[Endpoint],
                              test_anteil: float, seed: int) -> DataSplit:
    """Stratifizierter, patientenweiser Split in Dev und Test."""
    y = [int(label) for label in labels]
    dev_seq, test_seq, dev_y, test_y = train_test_split(
        sequenzen, labels, test_size=test_anteil, random_state=seed, stratify=y)
    return DataSplit(dev_sequences=dev_seq, test_sequences=test_seq,
                     dev_labels=dev_y, test_labels=test_y)


def pruefe_split_invarianten(zuordnung: pd.DataFrame, label_je_id: pd.Series) -> None:
    """Erzwingt die Integritaet des persistierten Splits.

    Prueft: keine doppelte subject_id, nur die Gruppen dev/test und jede vorkommende
    Klasse in beiden Teilmengen.

    Raises:
        ValueError: bei doppelter ID, unbekannter Gruppe oder fehlender Klasse.
    """
    if zuordnung["subject_id"].duplicated().any():
        raise ValueError("Split-Invariante verletzt: doppelte subject_id in der Zuordnung.")
    gruppen = set(zuordnung["gruppe"].unique())
    if not gruppen <= {"dev", "test"}:
        raise ValueError(f"Split-Invariante verletzt: unbekannte Gruppen {gruppen - {'dev', 'test'}}.")
    ids = [sid for sid in zuordnung["subject_id"] if sid in label_je_id.index]
    alle_klassen = {int(label_je_id[sid]) for sid in ids}
    for gruppe in ("dev", "test"):
        ids_gruppe = zuordnung.loc[zuordnung["gruppe"] == gruppe, "subject_id"]
        klassen = {int(label_je_id[sid]) for sid in ids_gruppe if sid in label_je_id.index}
        if alle_klassen - klassen:
            raise ValueError(
                f"Split-Invariante verletzt: Gruppe '{gruppe}' enthaelt nicht alle Klassen.")


def stratified_patient_split(labels: list[Endpoint], n_splits: int, seed: int) -> list:
    """Stratifizierte Faltungen ohne Patientenueberlappung; Liste von (train_idx, test_idx)."""
    y = np.array([int(label) for label in labels])
    kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(kfold.split(np.zeros(len(y)), y))


class CrossValidator:
    """Patientenweise, stratifizierte k-fache Kreuzvalidierung."""

    def __init__(self, n_splits: int = 4, seed: int = 42) -> None:
        """Setzt Faltungszahl und Seed."""
        self.n_splits = n_splits
        self.seed = seed

    def evaluate(self, classifier, sequenzen: list[PatientSequence],
                 labels: list[Endpoint]) -> pd.DataFrame:
        """Trainiert und bewertet je Faltung; haengt mittel/streuung/gesamt an.

        Args:
            classifier: unangepasster Klassifikator mit fit/predict (wird je Faltung neu angepasst).
            sequenzen: Dev-Sequenzen.
            labels: Endpunkt-Labels je Sequenz.

        Returns:
            DataFrame mit je einer Zeile pro Faltung (fold = 0..k-1) und den Zeilen
            "mittel", "streuung" und "gesamt".
        """
        zeilen, alle_wahr, alle_vorhersage, n_unentscheidbar_gesamt = [], [], [], 0
        for fold, (train_idx, test_idx) in enumerate(
                stratified_patient_split(labels, self.n_splits, self.seed)):
            classifier.fit([sequenzen[i] for i in train_idx], [labels[i] for i in train_idx])
            y_wahr = np.array([int(labels[i]) for i in test_idx])
            y_vorhersage = classifier.predict([sequenzen[i] for i in test_idx])
            werte = klassifikationskennzahlen(y_wahr, y_vorhersage)
            werte["n_unentscheidbar"] = int(classifier.n_unentscheidbar)
            werte["fold"] = str(fold)
            zeilen.append(werte)
            alle_wahr.append(y_wahr)
            alle_vorhersage.append(y_vorhersage)
            n_unentscheidbar_gesamt += int(classifier.n_unentscheidbar)

        je_fold = pd.DataFrame(zeilen)
        zahlen = je_fold.drop(columns="fold")
        mittel = {**zahlen.mean().to_dict(), "fold": "mittel"}
        streuung = {**zahlen.std().to_dict(), "fold": "streuung"}
        gesamt = klassifikationskennzahlen(np.concatenate(alle_wahr),
                                           np.concatenate(alle_vorhersage))
        gesamt.update({"n_unentscheidbar": n_unentscheidbar_gesamt, "fold": "gesamt"})
        ergebnis = pd.concat([je_fold, pd.DataFrame([mittel, streuung, gesamt])],
                             ignore_index=True)
        return ergebnis[["fold"] + [s for s in ergebnis.columns if s != "fold"]]
