# =======================
# Programm: metrics.py
# Datum: 20261105-0900
# Thema: Bewertungskennzahlen aus der Konfusionsmatrix (Accuracy, Precision, Recall, Spezifitaet, F1,
#        balanced accuracy mit 95-%-Intervall, NIR)
# Annahmen: binaere Bewertung; Positivklasse "DEATH" (Label 1), Negativklasse Label 0.
# Quelle: Chicco & Jurman 2020 (DOI 10.1186/s12864-019-6413-7)
# =======================
"""Bewertungskennzahlen des Klassifikators.

Grundlage ist die Konfusionsmatrix mit der Positivklasse "DEATH":

                     vorhergesagt NO_DEATH   vorhergesagt DEATH
    wahr NO_DEATH              TN                    FP
    wahr DEATH                 FN                    TP

Daraus werden abgeleitet:
- accuracy  = (TP + TN) / n              Anteil richtiger Entscheidungen
- precision = TP / (TP + FP)             Trefferanteil unter den "DEATH"-Vorhersagen
- recall    = TP / (TP + FN)             Anteil erkannter Fällen mit Tod (Sensitivitaet)
- spezifitaet = TN / (TN + FP)           Anteil richtig erkannter "NO_DEATH"
- f1        = 2 * P * R / (P + R)        harmonisches Mittel aus Precision und Recall
- balanced_accuracy = (recall + spezifitaet) / 2   mittlere klassenweise Trefferquote
- balanced_accuracy_ci_unten/_oben: 95-%-Intervall der balanced accuracy (Normalapproximation;
  Recall und Spezifitaet als unabhaengige Anteile, Standardfehler
  0,5 * sqrt(R(1-R)/n_DEATH + S(1-S)/n_NO_DEATH)); fehlt eine Klasse, ist das Intervall nan
- no_information_rate = max(n_0, n_1) / n  Accuracy der Regel "immer die haeufigere Klasse"

Die No-Information-Rate ist die Referenz fuer die Accuracy: Bei 90 % "NO_DEATH"
erreicht eine Regel, die nie "DEATH" sagt, schon 90 % Accuracy. Eine Accuracy ist nur
im Vergleich mit diesem Wert aussagekraeftig.
Die balanced accuracy ist die Kennzahl, die zur Entscheidungsregel passt: Die
Maximum-Likelihood-Entscheidung (Log-Likelihood-Quotient > 0) gewichtet beide Klassen gleich
und ist bei korrekt geschaetzten Ketten die Regel mit der hoechsten balanced accuracy.
Ein Quotient mit Nenner 0 wird als 0.0 ausgewiesen (z. B. precision, wenn nie
"DEATH" vorhergesagt wird).
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import confusion_matrix

POSITIV = 1   # Label "DEATH"
NEGATIV = 0   # Label "NO_DEATH"
Z_95 = 1.959964   # Quantil der Standardnormalverteilung fuer ein zweiseitiges 95-%-Intervall


def _quote(zaehler: float, nenner: float) -> float:
    """Division mit definiertem Ergebnis 0.0 bei Nenner 0."""
    return float(zaehler / nenner) if nenner > 0 else 0.0


def intervall_balanced_accuracy(recall: float, spezifitaet: float, n_positiv: int,
                                n_negativ: int, z: float = Z_95) -> tuple[float, float]:
    """95-%-Intervall der balanced accuracy per Normalapproximation.

    Recall und Spezifitaet sind Anteile in zwei disjunkten Patientengruppen und damit
    unabhaengig; die Varianz der balanced accuracy ist ein Viertel der Summe beider
    Varianzen. Fehlt eine Klasse, ist das Intervall nicht definiert (nan, nan).
    """
    if n_positiv == 0 or n_negativ == 0:
        return math.nan, math.nan
    ba = (recall + spezifitaet) / 2
    se = 0.5 * math.sqrt(recall * (1 - recall) / n_positiv
                         + spezifitaet * (1 - spezifitaet) / n_negativ)
    return ba - z * se, ba + z * se


def klassifikationskennzahlen(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Konfusionsmatrix und daraus abgeleitete Kennzahlen (Positivklasse "DEATH").

    Args:
        y_true: wahre Labels (0 = NO_DEATH, 1 = DEATH).
        y_pred: vorhergesagte Labels (gleiche Kodierung).

    Returns:
        dict mit tn, fp, fn, tp, accuracy, precision, recall, spezifitaet, f1,
        balanced_accuracy, balanced_accuracy_ci_unten, balanced_accuracy_ci_oben,
        n_no_death, n_death und no_information_rate.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tn, fp, fn, tp = (int(x) for x in
                      confusion_matrix(y_true, y_pred, labels=[NEGATIV, POSITIV]).ravel())
    n = tn + fp + fn + tp
    precision = _quote(tp, tp + fp)
    recall = _quote(tp, tp + fn)
    spezifitaet = _quote(tn, tn + fp)
    n_negativ, n_positiv = tn + fp, fn + tp
    ci_unten, ci_oben = intervall_balanced_accuracy(recall, spezifitaet, n_positiv, n_negativ)
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": _quote(tp + tn, n),
        "precision": precision,
        "recall": recall,
        "spezifitaet": spezifitaet,
        "f1": _quote(2 * precision * recall, precision + recall),
        "balanced_accuracy": (recall + spezifitaet) / 2,
        "balanced_accuracy_ci_unten": ci_unten,
        "balanced_accuracy_ci_oben": ci_oben,
        "n_no_death": n_negativ,
        "n_death": n_positiv,
        "no_information_rate": _quote(max(n_negativ, n_positiv), n),
    }
