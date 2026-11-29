# =======================
# Programm: sequences.py
# Datum: 20260928-1810
# Thema: Patientensequenzen (PatientSequence, build_sequences, Parquet-Ablage)
# Annahmen: Monatszustaende aus derive_monthly_states (Erstkontakt bis letzter Kontakt).
# =======================
"""Patientensequenzen: monatliche Zustandsfolgen vom Erstkontakt bis zum letzten Kontakt.

Eine PatientSequence enthaelt nur die Zustandsfolge. Das Endpunkt-Label wird nicht im
Objekt gefuehrt, sondern als separate Liste transportiert (genau eine Label-Quelle).
Da die Sequenzen bereits in der Aufbereitung am letzten Kontakt enden, verwenden
Training, Kreuzvalidierung und finaler Test die Sequenzen unveraendert.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from mph.preprocessing.states import State


@dataclass(slots=True)
class PatientSequence:
    """Monatliche Zustandssequenz eines Patienten.

    Attributes:
        subject_id: Patienten-ID.
        zustaende: Zustandsfolge; erster Eintrag = Erstkontaktmonat, letzter Eintrag =
            Monat des letzten Kontakts.
    """

    subject_id: int
    zustaende: list[State] = field(default_factory=list)

    @classmethod
    def from_monthly_states(cls, subject_id: int,
                            monats_zustaende: pd.DataFrame) -> "PatientSequence":
        """Baut die Sequenz aus den Monatszustaenden eines Patienten (geordnet nach monat_rel)."""
        geordnet = monats_zustaende.sort_values("monat_rel")
        return cls(subject_id=int(subject_id),
                   zustaende=[State(int(z)) for z in geordnet["zustand"]])


def build_sequences(monats_zustaende: pd.DataFrame,
                    langlaufend_min: int = 3) -> list[PatientSequence]:
    """Erzeugt je Patient eine Sequenz und filtert auf langlaufende Verlaeufe.

    Der Filter zaehlt die Monatszustaende der Sequenz. Weil jede Sequenz am letzten
    Kontakt endet, ist die Kohortendefinition fuer beide Endpunkte gleich
    (outcome-unabhaengig).

    Args:
        monats_zustaende: Lange Tabelle aus derive_monthly_states.
        langlaufend_min: Mindestzahl an Monatszustaenden je Patient (Standard 3).

    Returns:
        Liste der PatientSequence-Objekte (ohne Label).
    """
    sequenzen: list[PatientSequence] = []
    for sid, gruppe in monats_zustaende.groupby("subject_id"):
        sequenz = PatientSequence.from_monthly_states(sid, gruppe)
        if len(sequenz.zustaende) >= langlaufend_min:
            sequenzen.append(sequenz)
    return sequenzen


def to_frame(sequenzen: list[PatientSequence]) -> pd.DataFrame:
    """Serialisiert Sequenzen fuer die Parquet-Ablage (ohne Label)."""
    zeilen = [{"subject_id": s.subject_id, "zustaende": [int(z) for z in s.zustaende]}
              for s in sequenzen]
    return pd.DataFrame(zeilen, columns=["subject_id", "zustaende"])


def from_frame(df: pd.DataFrame) -> list[PatientSequence]:
    """Rekonstruiert Sequenzen aus der Parquet-Ablage."""
    return [PatientSequence(subject_id=int(zeile.subject_id),
                            zustaende=[State(int(z)) for z in zeile.zustaende])
            for zeile in df.itertuples(index=False)]
