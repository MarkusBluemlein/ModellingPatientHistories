# =======================
# Programm: test_metrics.py
# Datum: 20261105-0900
# Thema: Minimaltests Bewertungskennzahlen (Konfusionsmatrix, Accuracy, Precision, Recall, F1, NIR,
#        Intervall der balanced accuracy)
# Annahmen: pytest; mph-Paket importierbar; nur synthetische Mini-Daten (keine Rohdaten).
# =======================
"""Minimaltests fuer metrics.klassifikationskennzahlen."""
from __future__ import annotations

import numpy as np
import pytest

from mph.evaluation.metrics import intervall_balanced_accuracy, klassifikationskennzahlen


def test_kennzahlen_aus_konfusionsmatrix() -> None:
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 0])
    w = klassifikationskennzahlen(y_true, y_pred)
    assert (w["tn"], w["fp"], w["fn"], w["tp"]) == (6, 2, 1, 1)
    assert w["accuracy"] == pytest.approx(0.7)
    assert w["precision"] == pytest.approx(1 / 3)
    assert w["recall"] == pytest.approx(0.5)
    assert w["f1"] == pytest.approx(0.4)
    assert w["no_information_rate"] == pytest.approx(0.8)
    assert (w["n_no_death"], w["n_death"]) == (8, 2)
    assert w["spezifitaet"] == pytest.approx(0.75)
    assert w["balanced_accuracy"] == pytest.approx(0.625)


def test_immer_no_death_erreicht_nir_ohne_einen_treffer() -> None:
    y_true = np.array([0] * 9 + [1])
    w = klassifikationskennzahlen(y_true, np.zeros(10, dtype=int))
    assert w["accuracy"] == pytest.approx(w["no_information_rate"]) == pytest.approx(0.9)
    assert w["recall"] == 0.0 and w["precision"] == 0.0 and w["f1"] == 0.0
    assert w["balanced_accuracy"] == pytest.approx(0.5)   # nicht besser als Raten


def test_intervall_balanced_accuracy_handrechnung() -> None:
    # Konfusionsmatrix des finalen Tests der Voranalyse (TN/FP/FN/TP = 12037/6614/1479/2799):
    # Handrechnung 0,6498 +- 1,96 * 0,0040 = [0,642; 0,658].
    unten, oben = intervall_balanced_accuracy(2799 / 4278, 12037 / 18651, 4278, 18651)
    assert unten == pytest.approx(0.6419, abs=1e-4)
    assert oben == pytest.approx(0.6577, abs=1e-4)


def test_intervall_fehlt_bei_nur_einer_klasse() -> None:
    w = klassifikationskennzahlen(np.zeros(5, dtype=int), np.zeros(5, dtype=int))
    assert np.isnan(w["balanced_accuracy_ci_unten"]) and np.isnan(w["balanced_accuracy_ci_oben"])
