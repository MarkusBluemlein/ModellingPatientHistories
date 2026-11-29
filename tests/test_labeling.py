# =======================
# Programm: test_labeling.py
# Datum: 20261105-0900
# Thema: Minimaltest Labeling der Endpunkte (assign_endpoint_labels)
# Annahmen: pytest; mph-Paket importierbar; nur synthetische Mini-Daten (keine Rohdaten).
# =======================
"""Minimaltests fuer das Labeling der Endpunkte."""
from __future__ import annotations

import pandas as pd

from mph.preprocessing.labeling import Endpoint, assign_endpoint_labels


def test_assign_endpoint_labels() -> None:
    index = pd.DataFrame({"subject_id": [1, 2],
                          "has_documented_death": [True, False]})
    labels = assign_endpoint_labels(index)
    assert labels[1] == Endpoint.DEATH
    assert labels[2] == Endpoint.NO_DEATH
