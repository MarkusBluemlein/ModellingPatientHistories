# =======================
# Programm: test_experiment.py
# Datum: 20260823
# Thema: Tests fuer die Experiment-Verwaltung und die exp-bezogene Pfadbildung
# Annahmen: pytest; mph importierbar. Zielort: tests/test_experiment.py
# =======================
"""Tests fuer mph.experiment und die exp-bezogenen Pfade in mph.pipeline.artifacts."""
from __future__ import annotations

from pathlib import Path

from mph.config import Params
from mph.experiment import (
    juengstes_experiment,
    naechste_experiment_id,
    verfuegbare_experimente,
)
from mph.pipeline import artifacts as art


def _lege_experimente_an(basis: Path, *namen: str) -> None:
    for name in namen:
        (basis / name).mkdir(parents=True)


def test_naechste_nummer_pro_tag_ab_eins(tmp_path) -> None:
    assert naechste_experiment_id(tmp_path, "20260823") == "exp20260823-1"
    _lege_experimente_an(tmp_path, "exp20260823-1", "exp20260823-2")
    assert naechste_experiment_id(tmp_path, "20260823") == "exp20260823-3"
    # neuer Tag beginnt wieder bei 1
    assert naechste_experiment_id(tmp_path, "20260824") == "exp20260824-1"


def test_juengstes_und_verfuegbare(tmp_path) -> None:
    assert juengstes_experiment(tmp_path) is None
    _lege_experimente_an(tmp_path, "exp20260823-1", "exp20260823-2", "exp20260824-1", "kein_exp")
    assert juengstes_experiment(tmp_path) == "exp20260824-1"          # groesstes Datum, dann Nummer
    assert verfuegbare_experimente(tmp_path) == [
        "exp20260823-1", "exp20260823-2", "exp20260824-1"]           # 'kein_exp' ignoriert


def _params(tmp_path, exp_id="") -> Params:
    return Params(langlaufend_min=3, glaettung_alpha=0.0, test_anteil=0.2, n_splits=2, seed=42,
                  daten_pfad=tmp_path / "data/derived", ausgabe_pfad=tmp_path / "output",
                  exp_id=exp_id)


def test_pfade_mit_experiment(tmp_path) -> None:
    params = _params(tmp_path, exp_id="exp20260823-1")
    assert art.pfad_daten(params, art.PATIENT_INDEX) == \
        tmp_path / "data/derived/exp20260823-1/patient_index.parquet"
    assert art.pfad_ausgabe(params, art.CV_KENNZAHLEN) == \
        tmp_path / "output/exp20260823-1/cv_kennzahlen.csv"


def test_pfade_ohne_experiment_rueckwaertskompatibel(tmp_path) -> None:
    # Default exp_id="" -> kein Unterordner (bisheriges Verhalten).
    params = _params(tmp_path, exp_id="")
    assert art.pfad_daten(params, art.PATIENT_INDEX) == \
        tmp_path / "data/derived/patient_index.parquet"
