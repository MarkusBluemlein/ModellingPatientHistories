# =======================
# Programm: cohort.py
# Datum: 20261105-0900
# Thema: Bestand und Kohortenfluss (Ausschluesse zaehlen, Kohortenfilter, Dev/Test je Klasse)
# Annahmen: mv_patient_index enthaelt jeden Patienten aus patients mit den Kennzeichen
#           inconsistent_mortality und has_documented_death; last_contact leer = keine Zustandsfolge.
# =======================
"""Bestand und Kohortenfluss.

Die Datenbasis liefert alle Patienten von MIMIC-IV. Dieses Modul legt fest, welche
Patienten in den Bestand eingehen, und zaehlt jeden Schritt bis zur Kohorte:

0  Patienten in MIMIC-IV (Tabelle patients)
1  ausgeschlossen: ohne Krankenhaus- oder Notaufnahmekontakt (keine Zustandsfolge)
2  ausgeschlossen: inkonsistente Mortalitaet (Registertod vor einem spaeteren Kontakt)
3  Bestand
4  ausgeschlossen: Folgenlaenge L fuer L = 1, ..., langlaufend_min - 1
5  Kohorte (Folgenlaenge >= langlaufend_min)
6  Dev und Test

Jede Zeile nennt die Zahl der Patienten (n) und darunter die mit dokumentiertem Tod
(n_death). Der Kohortenfluss enthaelt nur aggregierte Zahlen (DUA) und ist die
Datengrundlage der Abbildung zum Kohortenfluss.
"""
from __future__ import annotations

import pandas as pd

from mph.preprocessing.labeling import Endpoint

SPALTEN = ["schritt", "beschreibung", "n", "n_death"]


def _zeile(schritt: str, beschreibung: str, tod: pd.Series) -> dict:
    """Eine Zeile des Kohortenflusses aus der Tod-Spalte der betroffenen Patienten."""
    return {"schritt": schritt, "beschreibung": beschreibung,
            "n": int(len(tod)), "n_death": int(tod.astype(bool).sum())}


def bilde_bestand(index: pd.DataFrame, events: pd.DataFrame
                  ) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Wendet die Ausschluesse an und zaehlt die Schritte 0 bis 3.

    Args:
        index: mv_patient_index (alle Patienten) mit last_contact, inconsistent_mortality
            und has_documented_death.
        events: mv_patient_events.

    Returns:
        (index_bestand, events_bestand, zeilen): Index und Episoden des Bestands sowie die
        Zeilen des Kohortenflusses bis zum Bestand.
    """
    tod = index["has_documented_death"]
    ohne_folge = index["last_contact"].isna()
    inkonsistent = index["inconsistent_mortality"].astype(bool) & ~ohne_folge
    im_bestand = ~ohne_folge & ~inkonsistent

    zeilen = [
        _zeile("0", "Patienten in MIMIC-IV (patients)", tod),
        _zeile("1", "ausgeschlossen: ohne Krankenhaus- oder Notaufnahmekontakt", tod[ohne_folge]),
        _zeile("2", "ausgeschlossen: inkonsistente Mortalitaet", tod[inkonsistent]),
        _zeile("3", "Bestand", tod[im_bestand]),
    ]
    index_bestand = index.loc[im_bestand].reset_index(drop=True)
    ids = set(index_bestand["subject_id"])
    events_bestand = events.loc[events["subject_id"].isin(ids)].reset_index(drop=True)
    return index_bestand, events_bestand, zeilen


def zeilen_kohortenfilter(laengen: pd.Series, tod_je_id: pd.Series,
                          langlaufend_min: int) -> list[dict]:
    """Zaehlt die Schritte 4 (Ausschluss je Folgenlaenge) und 5 (Kohorte).

    Args:
        laengen: Folgenlaenge (Zahl der Monatszustaende) je subject_id des Bestands.
        tod_je_id: has_documented_death je subject_id.
        langlaufend_min: Mindestzahl an Monatszustaenden der Kohorte.

    Returns:
        Zeilen des Kohortenflusses.
    """
    tod = tod_je_id.reindex(laengen.index)
    zeilen = [_zeile(f"4.{laenge}", f"ausgeschlossen: Folgenlaenge {laenge}",
                     tod[laengen == laenge])
              for laenge in range(1, langlaufend_min)]
    zeilen.append(_zeile("5", f"Kohorte (Folgenlaenge >= {langlaufend_min})",
                         tod[laengen >= langlaufend_min]))
    return zeilen


def zeilen_split(dev_labels: list[Endpoint], test_labels: list[Endpoint]) -> list[dict]:
    """Zaehlt Schritt 6: Dev und Test mit der Zahl der Patienten mit Tod (DEATH)."""
    def tod(labels: list[Endpoint]) -> pd.Series:
        return pd.Series([int(label) == int(Endpoint.DEATH) for label in labels], dtype=bool)
    return [_zeile("6a", "Dev (Training und Kreuzvalidierung)", tod(dev_labels)),
            _zeile("6b", "Test (finaler Test)", tod(test_labels))]


def als_tabelle(zeilen: list[dict]) -> pd.DataFrame:
    """Kohortenfluss als Tabelle mit festen Spalten."""
    return pd.DataFrame(zeilen, columns=SPALTEN)
