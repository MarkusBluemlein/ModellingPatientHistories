# =======================
# Programm: test_pipeline_refactor.py
# Datum: 20261107-1100
# Thema: Minimaltests Pipeline: Registry, Schnappschuss, Modell-JSON, End-to-End, Test, Ketten, Lambda,
#        Laengen-Referenzregel
# Annahmen: pytest; mph-Paket importierbar; nur synthetische Mini-Daten (keine Rohdaten).
# =======================
"""Minimaltests fuer Orchestrierung, Parameter-Schnappschuss, Modell-JSON und End-to-End-Lauf."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from mph import analysis
from mph.config import Params
from mph.io import write_parquet
from mph.model.classifier import MarkovLogLikelihoodClassifier
from mph.pipeline import artifacts as art
from mph.pipeline import run
from mph.preprocessing.labeling import Endpoint
from mph.preprocessing.sequences import PatientSequence
from mph.preprocessing.states import State

G, K = State.NO_CONTACT, State.CONTACT


def _params(tmp_path, alpha=1.0) -> Params:
    return Params(langlaufend_min=3, glaettung_alpha=alpha, test_anteil=0.3, n_splits=2,
                  seed=42, daten_pfad=tmp_path / "derived", ausgabe_pfad=tmp_path / "out")


def test_registry_schlank():
    assert not hasattr(art, "MANIFEST") and not hasattr(art, "benoetige_daten")
    assert not hasattr(art, "BASELINE_KENNZAHLEN")
    assert not hasattr(run, "run_baselines") and not hasattr(run, "export_model_for_app")


def test_parameter_schnappschuss_wird_angelegt(tmp_path):
    params = _params(tmp_path)
    inhalt = json.loads(art.sichere_parameter(params).read_text(encoding="utf-8"))
    assert inhalt["parameter"] == params.als_dict()
    assert art.lade_parameter(params)["parameter"]["langlaufend_min"] == 3
    art.sichere_parameter(params)                      # gleicher Satz: kein Abbruch


def test_parameter_abweichung_bricht_ab(tmp_path):
    art.sichere_parameter(_params(tmp_path))
    with pytest.raises(RuntimeError, match="glaettung_alpha"):
        art.sichere_parameter(_params(tmp_path, alpha=0.5))


def _mini_modell(alpha=0.5):
    train = [PatientSequence(1, [K, G, G, K]), PatientSequence(2, [K, K, G, K])]
    return MarkovLogLikelihoodClassifier(alpha=alpha).fit(
        train, [Endpoint.NO_DEATH, Endpoint.DEATH])


def test_modell_json_enthaelt_pi_und_p_ohne_prior(tmp_path):
    pfad = run.save_model_json(_mini_modell(), tmp_path / "m.json")
    inhalt = json.loads(pfad.read_text(encoding="utf-8"))
    assert inhalt["format"] == "markov-klassifikator"
    assert inhalt["zustandsraum"] == ["no_contact", "contact"]
    assert [k["name"] for k in inhalt["klassen"]] == ["no_death", "death"]
    for k in inhalt["klassen"]:
        assert k["anfangsverteilung"] == [0.0, 1.0]
        assert np.array(k["uebergangsmatrix"]).shape == (2, 2)
        assert "prior" not in k
    assert "klassen_prior_modus" not in inhalt


def test_modell_json_roundtrip(tmp_path):
    original = _mini_modell()
    geladen = run.load_model_json(run.save_model_json(original, tmp_path / "m.json"))
    assert geladen.klassen == original.klassen
    for k in original.klassen:
        assert np.allclose(geladen.ketten[k].uebergangsmatrix, original.ketten[k].uebergangsmatrix)
        assert np.allclose(geladen.ketten[k].anfangsverteilung, original.ketten[k].anfangsverteilung)
    x = [PatientSequence(9, [K, G, K])]
    assert np.allclose(geladen.log_likelihoods(x), original.log_likelihoods(x))


@pytest.mark.parametrize("stoerung", [
    lambda d: d.update(format="markov-klassifikator/v3"),      # alte Kennung wird abgelehnt
    lambda d: d["klassen"][0].update(anfangsverteilung=[0.5, 0.6]),
    lambda d: d["klassen"][1].update(uebergangsmatrix=[[0.5, 0.5], [0.2, 0.2]]),
    lambda d: d.update(zustandsraum=["no_contact", "contact", "tot"]),
    lambda d: d.update(klassen=d["klassen"][:1]),
])
def test_modell_json_validierung_lehnt_ab(tmp_path, stoerung):
    pfad = run.save_model_json(_mini_modell(), tmp_path / "m.json")
    inhalt = json.loads(pfad.read_text(encoding="utf-8"))
    stoerung(inhalt)
    pfad.write_text(json.dumps(inhalt), encoding="utf-8")
    with pytest.raises(ValueError):
        run.load_model_json(pfad)


# --- End-to-End auf synthetischen Mini-Daten -----------------------------------
def _synthetische_artefakte(params):
    """patient_index/patient_events als Parquet.

    20 Verlaeufe NO_DEATH und 12 Verlaeufe DEATH (Laenge 3), dazu je ein Patient ohne Kontakt,
    mit inkonsistenter Mortalitaet und mit Folgenlaenge 1 (Ausschluesse im Kohortenfluss).
    """
    basis = pd.Timestamp("2150-01-10")

    def monat(k):
        return basis + pd.DateOffset(months=k)

    events, index = [], []
    for i in range(1, 21):                       # Kontakt Monat 0 und 2
        for k in (0, 2):
            events.append({"subject_id": i, "starttime": monat(k),
                           "endtime": monat(k) + pd.Timedelta(days=5)})
        index.append({"subject_id": i, "first_contact": monat(0),
                      "last_contact": monat(2) + pd.Timedelta(days=5),
                      "dod": pd.NaT, "has_documented_death": False,
                      "inconsistent_mortality": False})
    for i in range(101, 113):                    # Kontakt Monat 0, 1, 2; Tod Monat 4
        for k in (0, 1, 2):
            events.append({"subject_id": i, "starttime": monat(k),
                           "endtime": monat(k) + pd.Timedelta(days=5)})
        index.append({"subject_id": i, "first_contact": monat(0),
                      "last_contact": monat(2) + pd.Timedelta(days=5),
                      "dod": monat(4), "has_documented_death": True,
                      "inconsistent_mortality": False})
    # Ausschluesse: ohne Kontakt, inkonsistente Mortalitaet, Folgenlaenge 1
    index.append({"subject_id": 900, "first_contact": pd.NaT, "last_contact": pd.NaT,
                  "dod": pd.NaT, "has_documented_death": False, "inconsistent_mortality": False})
    for k in (0, 3):
        events.append({"subject_id": 901, "starttime": monat(k), "endtime": monat(k)})
    index.append({"subject_id": 901, "first_contact": monat(0), "last_contact": monat(3),
                  "dod": monat(1), "has_documented_death": True, "inconsistent_mortality": True})
    events.append({"subject_id": 902, "starttime": monat(0), "endtime": monat(0)})
    index.append({"subject_id": 902, "first_contact": monat(0), "last_contact": monat(0),
                  "dod": pd.NaT, "has_documented_death": False, "inconsistent_mortality": False})
    write_parquet(pd.DataFrame(index), art.pfad_daten(params, art.PATIENT_INDEX))
    write_parquet(pd.DataFrame(events), art.pfad_daten(params, art.PATIENT_EVENTS))


def test_end_to_end_ohne_automatischen_test(tmp_path):
    params = _params(tmp_path)
    _synthetische_artefakte(params)
    modell = run.run_model_building(params)
    assert art.pfad_ausgabe(params, art.MODELL_JSON).exists()
    assert art.pfad_ausgabe(params, art.CV_KENNZAHLEN).exists()
    assert not art.pfad_ausgabe(params, art.TEST_KENNZAHLEN).exists()
    cv = pd.read_csv(art.pfad_ausgabe(params, art.CV_KENNZAHLEN))
    gesamt = cv[cv["fold"] == "gesamt"].iloc[0]
    assert gesamt["accuracy"] == 1.0              # Klassen synthetisch klar getrennt
    assert gesamt["balanced_accuracy"] == 1.0
    assert art.pfad_daten(params, art.LAUF_PARAMETER).exists()
    for k in modell.klassen:
        assert np.allclose(modell.ketten[k].anfangsverteilung, [0.0, 1.0])
    analysis.run_analysis(params)
    assert art.pfad_ausgabe(params, art.KENNZAHLEN).exists()


def test_kohortenfluss_zaehlt_jeden_schritt(tmp_path):
    params = _params(tmp_path)
    _synthetische_artefakte(params)
    run.run_model_building(params)
    fluss = pd.read_csv(art.pfad_ausgabe(params, art.KOHORTENFLUSS), dtype={"schritt": str})
    werte = dict(zip(fluss["schritt"], zip(fluss["n"], fluss["n_death"])))
    assert werte["0"] == (35, 13)          # alle Patienten, davon 12 + 1 mit Tod
    assert werte["1"] == (1, 0)            # ohne Kontakt
    assert werte["2"] == (1, 1)            # inkonsistente Mortalitaet
    assert werte["3"] == (33, 12)          # Bestand
    assert werte["4.1"] == (1, 0) and werte["4.2"] == (0, 0)
    assert werte["5"] == (32, 12)          # Kohorte
    assert werte["6a"][0] + werte["6b"][0] == 32
    assert werte["6a"][1] + werte["6b"][1] == 12


def test_finaler_test_getrennt_und_ueberschreibschutz(tmp_path):
    params = _params(tmp_path)
    _synthetische_artefakte(params)
    run.run_preprocessing(params)
    split = run.bilde_split(params)
    run.run_final_training(params, split)
    run.run_laengenregel_training(params, split)
    bericht = run.run_final_test(params, split)
    kennzahlen = set(bericht["kennzahl"])
    assert {"tn", "fp", "fn", "tp", "accuracy", "precision", "recall", "spezifitaet", "f1",
            "balanced_accuracy", "no_information_rate", "n_unentscheidbar"} <= kennzahlen
    assert "roc_auc" not in kennzahlen
    with pytest.raises(FileExistsError):
        run.run_final_test(params, split)
    run.run_final_test(params, split, ueberschreiben=True)


def test_ketten_je_klasse_end_to_end(tmp_path):
    """Ketten je Klasse auf dem Ergebnis der Modellbildung: Konsistenz und Ablage."""
    params = _params(tmp_path)          # alpha = 1.0: Pruefung beruecksichtigt die Glaettung
    _synthetische_artefakte(params)
    run.run_model_building(params)
    pfade = analysis.run_ketten_je_klasse(params)
    assert len(pfade) == 7 and all(p.exists() for p in pfade)
    tabelle = pd.read_csv(art.pfad_ausgabe(params, art.KETTEN_JE_KLASSE))
    assert set(tabelle["klasse"]) == {"NO_DEATH", "DEATH"}
    n_dev = len(run.lade_split(params).dev_sequences)
    assert tabelle.groupby("label")["n_verlaeufe"].first().sum() == n_dev


def test_lambda_verteilung_passt_zum_finalen_test(tmp_path):
    """Lambda-Verteilung auf dem Test: Anteile Lambda > 0 = Recall bzw. 1 - Spezifitaet."""
    params = _params(tmp_path)
    _synthetische_artefakte(params)
    run.run_model_building(params)
    run.run_final_test(params)
    pfade = analysis.run_lambda_verteilung(params)
    assert len(pfade) == 4 and all(p.exists() for p in pfade)
    tabelle = pd.read_csv(art.pfad_ausgabe(params, art.LAMBDA_JE_KLASSE))
    assert tabelle["n"].sum() == len(run.lade_split(params).test_sequences)


def test_visualisierung_mit_max_monate(tmp_path):
    params = _params(tmp_path)
    _synthetische_artefakte(params)
    run.run_preprocessing(params)
    pfade = analysis.run_visualization(params, je_klasse=2, max_monate=3)
    assert all(p.exists() for p in pfade)


def test_laengen_je_klasse_end_to_end(tmp_path):
    params = _params(tmp_path)
    _synthetische_artefakte(params)
    run.run_model_building(params)
    pfade = analysis.run_laengen_je_klasse(params)
    assert len(pfade) == 4 and all(p.exists() for p in pfade)
    tabelle = pd.read_csv(art.pfad_ausgabe(params, art.LAENGEN_JE_KLASSE))
    assert set(tabelle["kenngroesse"]) == {"laenge", "kontaktmonate", "kontaktfreie_monate",
                                           "kontaktphasen"}
    n_dev = len(run.lade_split(params).dev_sequences)
    assert tabelle[tabelle["kenngroesse"] == "laenge"]["n"].sum() == n_dev


def test_abdeckung_notaufnahme_abbildung(tmp_path):
    params = _params(tmp_path)
    art.verzeichnis_ausgabe(params).mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"anchor_year_group": ["2008 - 2010", "2020 - 2022"], "patienten": [5, 4],
                  "ed_edstays": [3, 0], "ed_transfers": [7, 6]}).to_csv(
        art.pfad_ausgabe(params, art.ABDECKUNG_NOTAUFNAHME), index=False)
    pfade = analysis.run_abdeckung_notaufnahme(params)
    assert all(p.exists() for p in pfade)


def test_laengenregel_vor_dem_test_festgelegt_und_im_test_angewandt(tmp_path):
    """Modellbildung legt die Laengenregel auf Dev fest; der Test wendet sie einmal an."""
    params = _params(tmp_path)
    _synthetische_artefakte(params)
    run.run_model_building(params)
    assert art.pfad_ausgabe(params, art.LAENGENREGEL_JSON).exists()
    cv = pd.read_csv(art.pfad_ausgabe(params, art.CV_KENNZAHLEN_LAENGENREGEL))
    assert {"mittel", "streuung", "gesamt"} <= set(cv["fold"].astype(str))
    assert not art.pfad_ausgabe(params, art.TEST_KENNZAHLEN_LAENGENREGEL).exists()

    run.run_final_test(params)
    vergleich = pd.read_csv(art.pfad_ausgabe(params, art.TEST_VERGLEICH))
    assert list(vergleich["verfahren"]) == ["markov_ketten_klassifikator", "laengenregel",
                                            "ohne_information"]
    ohne = vergleich.set_index("verfahren").loc["ohne_information"]
    assert ohne["balanced_accuracy"] == 0.5
    regel = pd.read_csv(art.pfad_ausgabe(params, art.TEST_KENNZAHLEN_LAENGENREGEL))
    ba_regel = float(regel.set_index("kennzahl").loc["balanced_accuracy", "wert"])
    assert ba_regel == vergleich.set_index("verfahren").loc["laengenregel", "balanced_accuracy"]
    with pytest.raises(FileExistsError):              # Ueberschreibschutz gilt fuer beide
        run.run_final_test(params)

