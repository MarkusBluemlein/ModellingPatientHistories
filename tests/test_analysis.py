# =======================
# Programm: test_analysis.py
# Datum: 20261108-1740
# Thema: Minimaltests Analysemodul (Kennzahlen, Ketten je Klasse, Lambda, Abbildungen)
# Annahmen: pytest; mph-Paket importierbar; nur synthetische Mini-Daten (keine Rohdaten).
# =======================
"""Minimaltests fuer das Analysemodul (Kennzahlen, Ketten je Klasse)."""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest

from mph import analysis
from mph.preprocessing.labeling import Endpoint, assign_endpoint_labels
from mph.preprocessing.sequences import PatientSequence
from mph.preprocessing.states import State
from mph.viz import plots

matplotlib.use("Agg")

G, K = State.NO_CONTACT, State.CONTACT


def test_patient_count_und_class_balance() -> None:
    index = pd.DataFrame({"subject_id": [1, 2, 3, 4],
                          "has_documented_death": [True, False, False, False]})
    assert analysis.patient_count(index) == 4
    balance = analysis.class_balance(assign_endpoint_labels(index))
    assert np.isclose(balance[int(Endpoint.DEATH)], 0.25)


def test_transition_counts_2x2() -> None:
    m = analysis.transition_counts([PatientSequence(1, [K, G, G, K])])
    assert m.shape == (2, 2)
    assert (m.loc["contact", "no_contact"], m.loc["no_contact", "no_contact"], m.loc["no_contact", "contact"]) == (1, 1, 1)


def test_row_normalize_haelt_nullzeile() -> None:
    anteile = analysis.row_normalize(np.array([[1.0, 1.0], [0.0, 0.0]]))
    assert np.allclose(anteile, [[0.5, 0.5], [0.0, 0.0]])


def test_months_per_patient_und_prevalence() -> None:
    monats = pd.DataFrame({"subject_id": [1, 1, 1, 2, 2], "monat_rel": [0, 1, 2, 0, 1],
                           "zustand": [1, 0, 1, 1, 1]})
    monate = analysis.months_per_patient(monats)
    assert monate[1] == 3 and monate[2] == 2
    praev = analysis.state_prevalence([PatientSequence(1, [K, G, K])])
    assert np.isclose(praev["CONTACT"], 2 / 3) and np.isclose(praev.sum(), 1.0)


def test_start_state_share() -> None:
    assert analysis.start_state_share([PatientSequence(1, [K, G]), PatientSequence(2, [K])]) == 1.0


def test_kennzahlen_tabelle_hat_kernzeilen() -> None:
    index = pd.DataFrame({"subject_id": [1, 2], "has_documented_death": [True, False]})
    events = pd.DataFrame({"subject_id": [1, 1, 2], "event_type": ["hosp", "ed", "hosp"]})
    seqs = [PatientSequence(1, [K, G, K]), PatientSequence(2, [K, K, G, K])]
    tab = analysis.kennzahlen_tabelle(index, events, seqs, assign_endpoint_labels(index),
                                      pd.Series({1: 3, 2: 4}), 3)
    kennzahlen = set(tab["kennzahl"])
    assert {"patientenzahl_N", "kohorte_langlaufend_N", "anteil_start_contact"} <= kennzahlen
    assert "praevalenz_tot" not in kennzahlen


# --- Ketten je Klasse (Abschnitt 6.3; neu 20261030) ------------------------------
def _ketten_daten():
    """Drei Folgen, zwei Klassen; Zaehlungen von Hand nachvollziehbar."""
    seqs = [PatientSequence(1, [K, G, G, K]),     # NO_DEATH: kg, gg, gk
            PatientSequence(2, [K, K, G, K]),     # DEATH: kk, kg, gk
            PatientSequence(3, [K, K, K])]        # DEATH: kk, kk
    return seqs, [0, 1, 1]


def test_zaehlungen_je_klasse_trennt_klassen() -> None:
    seqs, labels = _ketten_daten()
    z = analysis.zaehlungen_je_klasse(seqs, labels)
    assert sorted(z) == [0, 1]
    assert z[0][0].tolist() == [0, 1] and z[0][1].tolist() == [[1, 1], [1, 0]]
    assert z[1][0].tolist() == [0, 2] and z[1][1].tolist() == [[0, 1], [1, 3]]


def test_ketten_tabelle_konsistent_mit_modell() -> None:
    from mph.model.classifier import MarkovLogLikelihoodClassifier
    seqs, labels = _ketten_daten()
    modell = MarkovLogLikelihoodClassifier(alpha=0.0).fit(seqs, labels)
    z = analysis.zaehlungen_je_klasse(seqs, labels)
    analysis.pruefe_ketten_gegen_zaehlungen(modell, z)          # kein Abbruch
    tab = analysis.ketten_tabelle(modell, z)
    assert len(tab) == 4                                         # 2 Klassen x 2 Ausgangszustaende
    assert np.allclose(tab["p_nach_no_contact"] + tab["p_nach_contact"], 1.0)
    zeile = tab[(tab["label"] == 1) & (tab["ausgangszustand"] == "contact")].iloc[0]
    assert (zeile["n_uebergaenge"], zeile["n_nach_contact"], zeile["pi"]) == (4, 3, 1.0)
    assert np.isclose(zeile["mittlere_verweildauer"], 4.0)      # 1 / (1 - 0.75)


def test_pruefe_ketten_erkennt_abweichung() -> None:
    from mph.model.classifier import MarkovLogLikelihoodClassifier
    seqs, labels = _ketten_daten()
    modell = MarkovLogLikelihoodClassifier(alpha=0.0).fit(seqs, labels)
    modell.ketten[1].uebergangsmatrix = np.array([[0.5, 0.5], [0.5, 0.5]])
    with pytest.raises(ValueError):
        analysis.pruefe_ketten_gegen_zaehlungen(modell, analysis.zaehlungen_je_klasse(seqs, labels))


def test_log_quotienten_matrix() -> None:
    w = analysis.log_quotienten_matrix(np.array([[0.5, 0.5], [0.2, 0.8]]),
                                       np.array([[0.5, 0.5], [0.4, 0.6]]))
    assert np.allclose(w, [[0.0, 0.0], [np.log(0.5), np.log(0.8 / 0.6)]])


def test_heatmaps_nebeneinander_gemeinsame_farbskala() -> None:
    from mph.viz import plots
    fig = plots.plot_heatmaps_nebeneinander(
        {"a": np.array([[0.9, 0.1], [0.7, 0.3]]), "b": np.array([[0.8, 0.2], [0.5, 0.5]])}, "t")
    bilder = [ax.images[0] for ax in fig.axes if ax.images]
    assert len(bilder) == 2 and len(fig.axes) == 3               # zwei Teilbilder + Farbleiste
    assert bilder[0].get_clim() == bilder[1].get_clim() == (0.0, 1.0)



# --- Auswahl, Abbildungen und Lambda (neu 20261030-1930) ---------------------------
def test_auswahl_beachtet_max_monate_und_seed() -> None:
    seqs = [PatientSequence(i, [K] + [G] * (i % 30) + [K]) for i in range(1, 61)]
    labels = pd.Series({s.subject_id: int(s.subject_id % 3 == 0) for s in seqs})
    a1, titel, kandidaten = analysis._stratifizierte_auswahl(seqs, labels, 4, 42, max_monate=12)
    a2, _, _ = analysis._stratifizierte_auswahl(seqs, labels, 4, 42, max_monate=12)
    assert all(len(s.zustaende) <= 12 for s in a1)
    assert [s.subject_id for s in a1] == [s.subject_id for s in a2]      # reproduzierbar
    assert titel[0] == "death" and set(kandidaten) == {"death", "no death"}


def test_verlaufsgrafik_feste_achse_und_textbreite() -> None:
    fig = plots.plot_patient_trajectories([PatientSequence(1, [K, G, K])], State,
                                          zeilentitel=["death"], max_monate=24)
    achse = fig.axes[0]
    assert achse.get_xlim() == (0.5, 24.5)
    assert list(achse.get_xticks()) == [1, 6, 12, 18, 24]
    assert np.isclose(fig.get_figwidth(), plots.TEXTBREITE_ZOLL)


def test_histogramm_g1_schwelle_zwischen_den_balken() -> None:
    fig = plots.hist_states_per_patient(pd.Series([1] * 50 + [2] * 10 + [3, 4, 5, 9]), 3)
    achse = fig.axes[0]
    assert achse.get_yscale() == "log"
    assert any(np.isclose(linie.get_xdata()[0], 2.5) for linie in achse.lines)
    assert list(achse.get_xticks())[:2] == [1, 5]          # links nur die Marke 1


def test_lambda_werte_und_kennzahlen() -> None:
    from mph.model.classifier import MarkovLogLikelihoodClassifier
    seqs, labels = _ketten_daten()
    modell = MarkovLogLikelihoodClassifier(alpha=0.0).fit(seqs, labels)
    lam = analysis.lambda_werte(modell, seqs)
    ll = modell.log_likelihoods(seqs)
    assert np.allclose(lam, ll[:, 1] - ll[:, 0])
    vorhersage = np.asarray(modell.predict(seqs))
    assert ((lam > 0) == (vorhersage == 1)).all()            # Entscheidung = Lambda > 0
    tab = analysis.lambda_kennzahlen(lam, labels)
    assert list(tab["n"]) == [1, 2]


def test_pruefe_lambda_gegen_test() -> None:
    tab = pd.DataFrame({"label": [0, 1], "anteil_lambda_positiv": [0.3, 0.6]})
    passend = pd.DataFrame({"kennzahl": ["recall", "spezifitaet"], "wert": [0.6, 0.7]})
    analysis.pruefe_lambda_gegen_test(tab, passend)            # kein Abbruch
    with pytest.raises(ValueError):
        analysis.pruefe_lambda_gegen_test(
            tab, pd.DataFrame({"kennzahl": ["recall", "spezifitaet"], "wert": [0.5, 0.7]}))


def test_lambda_histogramm() -> None:
    fig = plots.hist_lambda_je_klasse({"no death": np.array([-1.0, -0.5, 0.2]),
                                       "death": np.array([0.4, 1.0, -0.1, np.nan])})
    assert fig.axes[0].get_legend() is not None


def test_verlaufskenngroessen_kontaktphasen() -> None:
    s = PatientSequence(1, [K, G, G, K, K, G, K])
    assert analysis.verlaufskenngroessen(s) == {"laenge": 7, "kontaktmonate": 4,
                                                "kontaktfreie_monate": 3, "kontaktphasen": 3}
