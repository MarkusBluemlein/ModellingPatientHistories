# =======================
# Skript: test_config.py
# Datum: 20261007-1610
# Thema: Minimaltests der validierten Laufkonfiguration
# Annahmen: pytest; mph-Paket importierbar.
# =======================
"""Minimaltests fuer die validierte Laufkonfiguration."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mph.config import Params, load_params


def _gueltig(**kw) -> Params:
    basis = dict(langlaufend_min=3, glaettung_alpha=0.0, test_anteil=0.2, n_splits=4,
                 seed=42, daten_pfad=Path("."), ausgabe_pfad=Path("."))
    basis.update(kw)
    return Params(**basis)


def test_gueltige_params_und_pfadumwandlung() -> None:
    p = _gueltig(daten_pfad="data/derived")
    assert p.daten_pfad == Path("data/derived")


@pytest.mark.parametrize("kw", [
    {"langlaufend_min": 0},
    {"glaettung_alpha": -1.0},
    {"test_anteil": 1.5},
    {"n_splits": 1},
])
def test_ungueltige_params_werfen(kw) -> None:
    with pytest.raises(ValueError):
        _gueltig(**kw)


def test_standardwerte_langlaufend_und_alpha() -> None:
    p = Params(daten_pfad=Path("."), ausgabe_pfad=Path("."), seed=1, test_anteil=0.2, n_splits=4)
    assert (p.langlaufend_min, p.glaettung_alpha) == (3, 0.0)


def _schreibe(pfad: Path, **zusatz) -> Path:
    werte = {"daten_pfad": "d", "ausgabe_pfad": "o", "seed": 1, "test_anteil": 0.2,
             "n_splits": 4, **zusatz}
    pfad.write_text(json.dumps(werte), encoding="utf-8")
    return pfad


def test_load_params_ergaenzt_standardwerte(tmp_path) -> None:
    p = load_params(_schreibe(tmp_path / "params.json"))
    assert (p.langlaufend_min, p.glaettung_alpha) == (3, 0.0)
    assert load_params(_schreibe(tmp_path / "p2.json", langlaufend_min=6)).langlaufend_min == 6


def test_load_params_pflichtfeld_fehlt(tmp_path) -> None:
    pfad = tmp_path / "params.json"
    pfad.write_text(json.dumps({"daten_pfad": "d", "ausgabe_pfad": "o", "seed": 1,
                                "test_anteil": 0.2}), encoding="utf-8")
    with pytest.raises(KeyError, match="n_splits"):
        load_params(pfad)


def test_als_dict_ist_json_faehig() -> None:
    werte = _gueltig().als_dict()
    assert json.loads(json.dumps(werte)) == werte
    assert werte["langlaufend_min"] == 3
