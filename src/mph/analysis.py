# =======================
# Programm: analysis.py
# Datum: 20261105-0900
# Thema: Begleitende Datenanalyse (Kennzahlen, Ketten je Klasse, Lambda-Verteilung, Folgenlaengen je Klasse,
#        Abdeckung der Notaufnahme, Orchestrierung)
# Annahmen: Artefakte patient_index/patient_events/sequences liegen als Parquet vor;
#           fuer Ketten je Klasse und Lambda-Verteilung zusaetzlich split_zuordnung.parquet
#           und das Modell-JSON (Kennung markov-klassifikator).
# =======================
"""Begleitende Datenanalyse (analysis): Kennzahlen und Orchestrierung.

Die reinen Kennzahlenfunktionen bleiben eigenstaendige, testbare Funktionen.
Die Orchestrierung (run_analysis, run_visualization) ist separat abgebildet.
Die Zeichenfunktionen verbleiben in mph.viz.plots.

Die Analyse ist vom deterministischen Modell-Stapellauf (mph.pipeline) getrennt und
laeuft ueber die schlanken Notebooks. Sie liest die abgelegten Artefakte und legt
Abbildungen sowie eine Kennzahlen-Tabelle (CSV) nach output/ ab.

Die Verlaufsgrafik ist klassenstratifiziert (je Klasse einige Patienten) und nutzt
einen lokalen, ueber den seed gesteuerten Zufallsgenerator. Fuer eine lesbare Druckseite
werden vor der Zufallsauswahl nur Verlaeufe mit hoechstens max_monate Monatszustaenden
zugelassen (exemplarische Auswahl, in der Caption zu nennen).

Ketten je Klasse (Abschnitt 6.3): run_ketten_je_klasse dokumentiert die beiden geschaetzten
Ketten des freigegebenen Modells. Die Zaehlungen werden auf genau den Dev-Folgen gebildet,
auf denen das finale Training lief; eine Konsistenzpruefung stellt sicher, dass pi und P des
Modell-JSON exakt aus diesen Zaehlungen folgen. Ausgegeben werden nur aggregierte Werte.

Lambda-Verteilung (Abschnitt 6.4): run_lambda_verteilung beschreibt die Werte des
Log-Likelihood-Quotienten auf den Testfolgen je wahrer Klasse. Das freigegebene Modell wird
nur angewendet, nicht veraendert; der Test wird beschrieben, nicht erneut ausgewertet. Eine
Pruefung gegen test_kennzahlen.csv stellt sicher, dass die Anteile Lambda > 0 genau Recall
und 1 - Spezifitaet des finalen Tests ergeben.

Folgenlaengen je Klasse (Abschnitt 6.5.4): run_laengen_je_klasse beschreibt auf den Dev-Folgen
Laenge, Kontaktmonate, kontaktfreie Monate und Kontaktphasen je Klasse. Diese drei Groessen
bestimmen Lambda vollstaendig (Startregel: jede Folge beginnt und endet mit CONTACT).

Abdeckung der Notaufnahme: run_abdeckung_notaufnahme zeichnet das Ergebnis von
sql/abdeckung_notaufnahme.sql (edstays gegenueber transfers je Ankerjahresgruppe).

Datenanalyse und Abbildungen beziehen sich auf den Bestand (mph.preprocessing.cohort).
Abbildungen: englische Beschriftungen (anzeigename), ohne Titel (Caption in LaTeX); die
Daten hinter einer Abbildung werden, wo moeglich, als csv mit abgelegt.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mph.config import Params
from mph.io import read_parquet, save_figure
from mph.model.classifier import MarkovLogLikelihoodClassifier
from mph.model.markov_chain import estimate_initial_distribution, estimate_transition_matrix
from mph.pipeline import artifacts as art
from mph.pipeline.run import lade_split, load_model_json
from mph.preprocessing import cohort
from mph.preprocessing.labeling import Endpoint, assign_endpoint_labels
from mph.preprocessing.sequences import PatientSequence, from_frame
from mph.preprocessing.states import State, derive_monthly_states
from mph.viz import plots


# ---------------------------------------------------------------------------
# Reine Kennzahlenfunktionen
# ---------------------------------------------------------------------------
def patient_count(patient_index: pd.DataFrame) -> int:
    """Anzahl der Patienten im Bestand (A1)."""
    return int(patient_index["subject_id"].nunique())


def class_balance(labels: pd.Series) -> pd.Series:
    """Relatives Verhaeltnis NO_DEATH vs. DEATH."""
    return labels.value_counts(normalize=True).sort_index()


def events_per_patient(events: pd.DataFrame) -> pd.Series:
    """Anzahl Episoden je Patient (Grundlage des Histogramms)."""
    return events.groupby("subject_id").size()


def months_per_patient(monats_zustaende: pd.DataFrame) -> pd.Series:
    """Monatszustaende je Patient auf dem Gesamtbestand (Erstkontakt bis letzter Kontakt).

    Grundlage des Histogramms zur Schwelle langlaufend_min (ungefilterter Bestand).
    """
    return monats_zustaende.groupby("subject_id").size()


def states_per_patient(sequenzen: list[PatientSequence]) -> pd.Series:
    """Laenge der Zustandsfolge je Sequenz."""
    daten = {s.subject_id: len(s.zustaende) for s in sequenzen}
    return pd.Series(daten, name="monatszustaende")


def transition_counts(sequenzen: list[PatientSequence]) -> pd.DataFrame:
    """Empirische Uebergangszaehlmatrix der Kohorte (deskriptiv, 2x2 NO_CONTACT/CONTACT)."""
    matrix = np.zeros((len(State), len(State)), dtype=int)
    for s in sequenzen:
        for a, b in zip(s.zustaende[:-1], s.zustaende[1:]):
            matrix[int(a), int(b)] += 1
    namen = [z.name.lower() for z in State]
    return pd.DataFrame(matrix, index=namen, columns=namen)


def start_state_share(sequenzen: list[PatientSequence]) -> float:
    """Anteil der Sequenzen, die mit CONTACT beginnen (Pruefung der Startregel; erwartet 1.0)."""
    if not sequenzen:
        return float("nan")
    return float(np.mean([s.zustaende[0] == State.CONTACT for s in sequenzen]))


def row_normalize(zaehlmatrix: np.ndarray) -> np.ndarray:
    """Normiert eine Zaehlmatrix zeilenweise zu Anteilen.

    Eine Nullzeile (kein beobachteter Ausgang) bleibt eine Nullzeile; es wird nicht
    durch 0 geteilt. Zaehlen (transition_counts) und Normieren sind bewusst getrennt.
    """
    zaehlungen = np.asarray(zaehlmatrix, dtype=float)
    zeilensumme = zaehlungen.sum(axis=1, keepdims=True)
    return np.divide(zaehlungen, zeilensumme,
                     out=np.zeros_like(zaehlungen), where=zeilensumme != 0)


def state_prevalence(sequenzen: list[PatientSequence]) -> pd.Series:
    """Relative Haeufigkeit der Zustaende ueber alle Monatszustaende."""
    zaehler = {z.name: 0 for z in State}
    for s in sequenzen:
        for z in s.zustaende:
            zaehler[State(int(z)).name] += 1
    serie = pd.Series(zaehler, dtype=float)
    summe = serie.sum()
    return serie / summe if summe > 0 else serie


def kennzahlen_tabelle(patient_index: pd.DataFrame, events: pd.DataFrame,
                       sequenzen: list[PatientSequence], labels: pd.Series,
                       monate_je_patient: pd.Series,
                       langlaufend_min: int) -> pd.DataFrame:
    """Kompakte Kennzahlen-Tabelle (kennzahl, wert) fuer die CSV-Ablage.

    Buendelt die wichtigsten deskriptiven Kennzahlen als abgelegtes Ergebnis, damit
    das Analyse-Notebook alle Werte anzeigen kann.
    """
    balance = class_balance(labels)
    praevalenz = state_prevalence(sequenzen)
    unter_schwelle = float((monate_je_patient < langlaufend_min).mean())
    zeilen = [
        ("patientenzahl_N", patient_count(patient_index)),
        ("episoden_gesamt", int(len(events))),
        ("anteil_death", float(balance.get(int(Endpoint.DEATH), 0.0))),
        ("anteil_no_death", float(balance.get(int(Endpoint.NO_DEATH), 0.0))),
        ("median_episoden_je_patient", float(events_per_patient(events).median())),
        ("median_monate_je_patient", float(monate_je_patient.median())),
        ("anteil_unter_schwelle_langlaufend", unter_schwelle),
        ("kohorte_langlaufend_N", int(len(sequenzen))),
        ("praevalenz_no_contact", float(praevalenz.get("NO_CONTACT", 0.0))),
        ("praevalenz_contact", float(praevalenz.get("CONTACT", 0.0))),
        ("anteil_start_contact", start_state_share(sequenzen)),
    ]
    return pd.DataFrame(zeilen, columns=["kennzahl", "wert"])


# ---------------------------------------------------------------------------
# Ketten je Klasse (Abschnitt 6.3)
# ---------------------------------------------------------------------------
def klassenname(label: int) -> str:
    """Name einer Klasse wie im Code, z. B. 1 -> 'DEATH', 0 -> 'NO_DEATH'."""
    return Endpoint(int(label)).name


ANZEIGE_KLASSE = {int(Endpoint.NO_DEATH): "no death",
                  int(Endpoint.DEATH): "death"}


def anzeigename(label: int) -> str:
    """Englischer Klassenname fuer Abbildungen (1 -> 'death', 0 -> 'no death')."""
    return ANZEIGE_KLASSE[int(label)]


def zaehlungen_je_klasse(sequenzen: list[PatientSequence], labels: Sequence[int]
                         ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Startzaehlungen (Vektor) und Uebergangszaehlungen (2x2-Matrix) je Klasse.

    Grundlage der Dokumentation der geschaetzten Ketten. Die Zaehlung je Klasse nutzt
    dieselbe Logik wie transition_counts (Kohorte), nur getrennt nach Endpunkt-Label.

    Args:
        sequenzen: Folgen, z. B. DataSplit.dev_sequences (Datenbasis des finalen Trainings).
        labels: Endpunkt-Labels in derselben Reihenfolge wie sequenzen.

    Returns:
        Dictionary label -> (startzaehlungen, uebergangszaehlungen), aufsteigend nach Label.

    Raises:
        ValueError: wenn sequenzen und labels unterschiedlich lang sind.
    """
    if len(sequenzen) != len(labels):
        raise ValueError("sequenzen und labels muessen gleich lang sein.")
    ergebnis: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for klasse in sorted({int(label) for label in labels}):
        gruppe = [s for s, label in zip(sequenzen, labels) if int(label) == klasse]
        starts = np.zeros(len(State), dtype=int)
        for s in gruppe:
            if s.zustaende:
                starts[int(s.zustaende[0])] += 1
        ergebnis[klasse] = (starts, transition_counts(gruppe).to_numpy())
    return ergebnis


def pruefe_ketten_gegen_zaehlungen(modell: MarkovLogLikelihoodClassifier,
                                   zaehlungen: dict[int, tuple[np.ndarray, np.ndarray]]
                                   ) -> None:
    """Prueft, dass pi und P des Modells exakt aus den Zaehlungen folgen.

    Die Schaetzung wird mit denselben Funktionen wie im Training nachgerechnet
    (estimate_initial_distribution, estimate_transition_matrix mit der Glaettung des
    Modells). Stimmen die Werte nicht ueberein, passen Modell-JSON und Datenbasis nicht
    zusammen (z. B. falsches Experiment oder Zaehlung auf der ganzen Kohorte statt auf Dev).

    Raises:
        ValueError: bei abweichenden Klassen oder abweichenden Parametern.
    """
    if sorted(zaehlungen) != sorted(modell.klassen):
        raise ValueError(f"Klassen der Zaehlungen {sorted(zaehlungen)} != Klassen des "
                         f"Modells {sorted(modell.klassen)}.")
    for klasse, (starts, uebergaenge) in zaehlungen.items():
        kette = modell.ketten[klasse]
        pi = estimate_initial_distribution(starts)
        matrix = estimate_transition_matrix(uebergaenge, modell.alpha)
        if not (np.allclose(kette.anfangsverteilung, pi)
                and np.allclose(kette.uebergangsmatrix, matrix)):
            raise ValueError(f"Klasse {klassenname(klasse)}: pi/P des Modells folgen nicht "
                             f"aus den Zaehlungen (Experiment und Datenbasis pruefen).")


def ketten_tabelle(modell: MarkovLogLikelihoodClassifier,
                   zaehlungen: dict[int, tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Tabelle der geschaetzten Ketten: eine Zeile je Klasse und Ausgangszustand.

    Spalten: label, klasse, n_verlaeufe (Folgen der Klasse), ausgangszustand, n_start und pi
    (Startzaehlung und Anfangsverteilung), n_uebergaenge (Zeilensumme der Zaehlmatrix),
    n_nach_no_contact/n_nach_contact (Zaehlungen), p_nach_no_contact/p_nach_contact (Zeile von P) und
    mittlere_verweildauer = 1 / (1 - p_ii) in Monaten (Erwartungswert der geometrisch
    verteilten Verweildauer bei erster Ordnung; inf bei p_ii = 1).
    """
    namen = [z.name.lower() for z in State]
    zeilen = []
    for klasse in modell.klassen:
        starts, uebergaenge = zaehlungen[klasse]
        kette = modell.ketten[klasse]
        for i, zustand in enumerate(namen):
            p_bleiben = float(kette.uebergangsmatrix[i, i])
            verweildauer = float("inf") if p_bleiben >= 1.0 else 1.0 / (1.0 - p_bleiben)
            zeilen.append({
                "label": int(klasse),
                "klasse": klassenname(klasse),
                "n_verlaeufe": int(starts.sum()),
                "ausgangszustand": zustand,
                "n_start": int(starts[i]),
                "pi": float(kette.anfangsverteilung[i]),
                "n_uebergaenge": int(uebergaenge[i].sum()),
                "n_nach_no_contact": int(uebergaenge[i, int(State.NO_CONTACT)]),
                "n_nach_contact": int(uebergaenge[i, int(State.CONTACT)]),
                "p_nach_no_contact": float(kette.uebergangsmatrix[i, int(State.NO_CONTACT)]),
                "p_nach_contact": float(kette.uebergangsmatrix[i, int(State.CONTACT)]),
                "mittlere_verweildauer": verweildauer,
            })
    return pd.DataFrame(zeilen)


def log_quotienten_matrix(p_zaehler: np.ndarray, p_nenner: np.ndarray) -> np.ndarray:
    """Gewichtsmatrix w_ij = ln(p_zaehler_ij / p_nenner_ij) (natuerlicher Logarithmus).

    Mit p_zaehler = P(DEATH) und p_nenner = P(NO_DEATH) gilt fuer jeden Verlauf
    Lambda(x) = Startterm + Summe_ij n_ij(x) * w_ij; der Startterm ist bei pi = (0; 1) in
    beiden Ketten 0. Positive Gewichte sprechen fuer "DEATH", negative dagegen.
    Eine Null im Zaehler (Nenner) ergibt -inf (+inf), zwei Nullen ergeben nan.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.log(np.asarray(p_zaehler, dtype=float))
                - np.log(np.asarray(p_nenner, dtype=float)))


# ---------------------------------------------------------------------------
# Verteilung des Log-Likelihood-Quotienten (Abschnitt 6.4)
# ---------------------------------------------------------------------------
def lambda_werte(modell: MarkovLogLikelihoodClassifier,
                 sequenzen: list[PatientSequence]) -> np.ndarray:
    """Log-Likelihood-Quotient Lambda(x) = l_death(x) - l_no_death(x) je Folge.

    Folgen, die unter beiden Ketten unmoeglich sind (beide Log-Likelihoods -inf), erhalten
    nan; der Klassifikator ordnet sie per Konvention "NO_DEATH" zu.
    """
    ll = modell.log_likelihoods(sequenzen)
    spalte_v = modell.klassen.index(int(Endpoint.DEATH))
    spalte_g = modell.klassen.index(int(Endpoint.NO_DEATH))
    with np.errstate(invalid="ignore"):
        return ll[:, spalte_v] - ll[:, spalte_g]


def lambda_kennzahlen(lam: np.ndarray, labels: Sequence[int]) -> pd.DataFrame:
    """Kennzahlen der Lambda-Verteilung je wahrer Klasse (nur Aggregate).

    Spalten: label, klasse, n, n_nicht_endlich, anteil_lambda_positiv (Anteil mit
    Entscheidung "DEATH"), mittelwert, q05, q25, median, q75, q95 (ueber die endlichen
    Werte). anteil_lambda_positiv ist fuer "DEATH" der Recall und fuer
    "NO_DEATH" 1 - Spezifitaet.
    """
    lam = np.asarray(lam, dtype=float)
    y = np.asarray([int(label) for label in labels])
    zeilen = []
    for klasse in sorted(set(y.tolist())):
        werte = lam[y == klasse]
        endlich = werte[np.isfinite(werte)]
        quantile = (np.quantile(endlich, [0.05, 0.25, 0.5, 0.75, 0.95])
                    if endlich.size else [np.nan] * 5)
        zeilen.append({
            "label": klasse, "klasse": klassenname(klasse), "n": int(werte.size),
            "n_nicht_endlich": int(werte.size - endlich.size),
            "anteil_lambda_positiv": float(np.mean(np.nan_to_num(werte, nan=0.0) > 0)),
            "mittelwert": float(endlich.mean()) if endlich.size else float("nan"),
            "q05": float(quantile[0]), "q25": float(quantile[1]), "median": float(quantile[2]),
            "q75": float(quantile[3]), "q95": float(quantile[4]),
        })
    return pd.DataFrame(zeilen)


def pruefe_lambda_gegen_test(tabelle: pd.DataFrame, test_kennzahlen: pd.DataFrame) -> None:
    """Prueft die Lambda-Anteile gegen den Bericht des finalen Tests.

    Die Entscheidung lautet "DEATH" genau dann, wenn Lambda > 0 (Gleichstand und
    unmoegliche Verlaeufe -> "NO_DEATH"). Daher muss gelten:
    Anteil Lambda > 0 unter "DEATH" = Recall, unter "NO_DEATH" = 1 - Spezifitaet.

    Raises:
        ValueError: bei Abweichung (z. B. anderes Modell oder anderer Split als im Test).
    """
    bericht = dict(zip(test_kennzahlen["kennzahl"], test_kennzahlen["wert"].astype(float)))
    anteil = dict(zip(tabelle["label"], tabelle["anteil_lambda_positiv"]))
    soll = {int(Endpoint.DEATH): bericht["recall"],
            int(Endpoint.NO_DEATH): 1.0 - bericht["spezifitaet"]}
    for klasse, wert in soll.items():
        if not np.isclose(anteil[klasse], wert, atol=1e-9):
            raise ValueError(f"Klasse {klassenname(klasse)}: Anteil Lambda > 0 = "
                             f"{anteil[klasse]:.6f} passt nicht zum finalen Test ({wert:.6f}).")


# ---------------------------------------------------------------------------
# Orchestrierung
# ---------------------------------------------------------------------------
def run_analysis(params: Params) -> Path:
    """Datenanalyse: deskriptive Kennzahlen, Histogramme, Heatmap und Kennzahlen-CSV.

    Nutzt genau die drei abgelegten Artefakte patient_index, patient_events und
    sequences (keine DB-Anbindung noetig). Fehlt eine Datei, meldet pandas den Pfad.

    Returns:
        Pfad der geschriebenen Kennzahlen-CSV.
    """
    index = read_parquet(art.pfad_daten(params, art.PATIENT_INDEX))
    events = read_parquet(art.pfad_daten(params, art.PATIENT_EVENTS))
    index, events, _ = cohort.bilde_bestand(index, events)   # Analyse auf dem Bestand
    sequenzen = from_frame(read_parquet(art.pfad_daten(params, art.SEQUENCES)))
    labels = assign_endpoint_labels(index)

    print("Patienten im Bestand:", patient_count(index))

    episoden = events_per_patient(events)
    figur_events = plots.hist_events_per_patient(episoden)
    save_figure(figur_events, art.pfad_ausgabe(params, art.HIST_EVENTS),
                daten=_haeufigkeiten(episoden, "episoden_je_patient"))
    plt.close(figur_events)

    # Schwellwertpruefung auf dem ungefilterten Bestand.
    monate_je_patient = months_per_patient(derive_monthly_states(events, index))
    figur_states = plots.hist_states_per_patient(monate_je_patient, params.langlaufend_min)
    save_figure(figur_states, art.pfad_ausgabe(params, art.HIST_STATES),
                daten=_haeufigkeiten(monate_je_patient, "monatszustaende_je_patient"))
    plt.close(figur_states)

    zaehlmatrix = transition_counts(sequenzen)
    anteile = row_normalize(zaehlmatrix.to_numpy())   # zeilenweise Anteile
    figur_heat = plots.plot_transition_heatmap(anteile)
    save_figure(figur_heat, art.pfad_ausgabe(params, art.HEATMAP),
                daten=zaehlmatrix.reset_index(names="von"))
    plt.close(figur_heat)

    tabelle = kennzahlen_tabelle(index, events, sequenzen, labels,
                                 monate_je_patient, params.langlaufend_min)
    art.verzeichnis_ausgabe(params).mkdir(parents=True, exist_ok=True)
    ziel = art.pfad_ausgabe(params, art.KENNZAHLEN)
    tabelle.to_csv(ziel, index=False)
    return ziel


def _stratifizierte_auswahl(sequenzen: list[PatientSequence], labels: pd.Series,
                            je_klasse: int, seed: int, max_monate: "int | None" = None
                            ) -> tuple[list[PatientSequence], list[str], dict[str, int]]:
    """Waehlt je Klasse einige Sequenzen mit lokalem, seed-gesteuertem Generator.

    Mit max_monate werden vor der Zufallsauswahl nur Sequenzen mit hoechstens max_monate
    Monatszustaenden als Kandidaten zugelassen (exemplarische, druckbare Auswahl).

    Returns:
        (auswahl, zeilentitel, kandidaten): gewaehlte Sequenzen (zuerst "death", dann
        "no death"), englische Zeilentitel und Zahl der Kandidaten je Klasse.
    """
    rng = np.random.default_rng(seed)
    auswahl: list[PatientSequence] = []
    titel: list[str] = []
    kandidaten: dict[str, int] = {}
    for endpoint in (Endpoint.DEATH, Endpoint.NO_DEATH):
        name = anzeigename(endpoint)
        gruppe = [s for s in sequenzen if int(labels[s.subject_id]) == int(endpoint)
                  and (max_monate is None or len(s.zustaende) <= max_monate)]
        kandidaten[name] = len(gruppe)
        if not gruppe:
            continue
        anzahl = min(je_klasse, len(gruppe))
        idx = rng.choice(len(gruppe), size=anzahl, replace=False)
        for i in sorted(idx):
            auswahl.append(gruppe[i])
            titel.append(name)
    return auswahl, titel, kandidaten


def run_visualization(params: Params, je_klasse: int = 5,
                      max_monate: "int | None" = 24) -> list[Path]:
    """Visualisierung: 'Ergebnis Patientenverlaeufe' klassenstratifiziert (PNG + PDF).

    Exemplarische Auswahl: je Klasse je_klasse Patienten, zufaellig (seed) aus den Verlaeufen
    mit hoechstens max_monate Monatszustaenden (None = ohne Begrenzung). Die x-Achse reicht
    fest bis max_monate. Die Abbildung enthaelt keine IDs und keine Daten; die Angaben zur
    Auswahl (Filter, seed, Kandidaten) werden ausgegeben und gehoeren in die Caption.
    """
    index = read_parquet(art.pfad_daten(params, art.PATIENT_INDEX))
    sequenzen = from_frame(read_parquet(art.pfad_daten(params, art.SEQUENCES)))
    labels = assign_endpoint_labels(index)

    auswahl, titel, kandidaten = _stratifizierte_auswahl(
        sequenzen, labels, je_klasse, params.seed, max_monate)
    grenze = "ohne Begrenzung" if max_monate is None else f"<= {max_monate} Monatszustaende"
    print(f"Auswahl: je Klasse {je_klasse} Patienten, seed {params.seed}, Kandidaten "
          f"({grenze}): " + ", ".join(f"{k} {v}" for k, v in kandidaten.items()))
    figur = plots.plot_patient_trajectories(auswahl, State, zeilentitel=titel,
                                            max_monate=max_monate)
    pfade = save_figure(figur, art.pfad_ausgabe(params, art.VERLAEUFE))
    plt.close(figur)
    return pfade


def run_ketten_je_klasse(params: Params) -> list[Path]:
    """Ketten je Klasse (Abschnitt 6.3): Tabelle (CSV) und Heatmaps (PNG + PDF).

    Liest das freigegebene Modell-JSON und den persistierten Split (mit Invariantenpruefung),
    zaehlt Starts und Uebergaenge je Klasse auf den Dev-Folgen (Datenbasis des finalen
    Trainings) und prueft, dass pi und P des Modells exakt daraus folgen. Abgelegt werden:
    ketten_je_klasse.csv, die Uebergangsmatrizen beider Klassen mit gemeinsamer Farbskala und
    die Gewichtsmatrix ln(p_death / p_no_death). Nur aggregierte Werte (DUA).

    Returns:
        Pfade [csv, heatmap.png, heatmap.pdf, heatmap.csv, gewichte.png, gewichte.pdf,
        gewichte.csv].
    """
    modell = load_model_json(art.pfad_ausgabe(params, art.MODELL_JSON))
    split = lade_split(params)
    zaehlungen = zaehlungen_je_klasse(split.dev_sequences,
                                      [int(label) for label in split.dev_labels])
    pruefe_ketten_gegen_zaehlungen(modell, zaehlungen)

    art.verzeichnis_ausgabe(params).mkdir(parents=True, exist_ok=True)
    ziel_csv = art.pfad_ausgabe(params, art.KETTEN_JE_KLASSE)
    tabelle = ketten_tabelle(modell, zaehlungen)
    tabelle.to_csv(ziel_csv, index=False)

    matrizen = {anzeigename(k): modell.ketten[k].uebergangsmatrix for k in modell.klassen}
    figur_p = plots.plot_heatmaps_nebeneinander(matrizen, farbleiste="Transition probability")
    pfade = save_figure(figur_p, art.pfad_ausgabe(params, art.HEATMAP_KETTEN), daten=tabelle)
    plt.close(figur_p)                               # keine Doppelanzeige im Notebook

    gewichte = log_quotienten_matrix(
        modell.ketten[int(Endpoint.DEATH)].uebergangsmatrix,
        modell.ketten[int(Endpoint.NO_DEATH)].uebergangsmatrix)
    endlich = gewichte[np.isfinite(gewichte)]
    grenze = float(np.abs(endlich).max()) if endlich.size else 1.0   # symmetrische Farbskala
    figur_w = plots.plot_heatmaps_nebeneinander(
        {"Weight w = ln(p_death / p_no_death)": gewichte},
        vmin=-grenze, vmax=grenze, fmt="{:+.3f}", cmap="RdBu_r")
    daten_w = pd.DataFrame(gewichte, columns=[z.name for z in State]).assign(
        von=[z.name for z in State])[["von", *[z.name for z in State]]]
    pfade += save_figure(figur_w, art.pfad_ausgabe(params, art.HEATMAP_GEWICHTE), daten=daten_w)
    plt.close(figur_w)
    return [ziel_csv, *pfade]


def run_lambda_verteilung(params: Params) -> list[Path]:
    """Verteilung von Lambda je wahrer Klasse auf den Testfolgen (Abschnitt 6.4).

    Laedt das freigegebene Modell-JSON und den persistierten Split, berechnet Lambda fuer
    alle Testfolgen und legt ab: lambda_je_klasse.csv (Kennzahlen je Klasse, nur Aggregate)
    und hist_lambda_je_klasse (PNG + PDF). Liegt test_kennzahlen.csv vor, wird geprueft,
    dass die Anteile Lambda > 0 genau Recall und 1 - Spezifitaet des finalen Tests ergeben.
    Das Modell wird nicht veraendert und der Testbericht nicht ueberschrieben.

    Returns:
        Pfade [csv, histogramm.png, histogramm.pdf, histogramm.csv].
    """
    modell = load_model_json(art.pfad_ausgabe(params, art.MODELL_JSON))
    split = lade_split(params)
    y_test = [int(label) for label in split.test_labels]
    lam = lambda_werte(modell, split.test_sequences)
    tabelle = lambda_kennzahlen(lam, y_test)

    bericht = art.pfad_ausgabe(params, art.TEST_KENNZAHLEN)
    if bericht.exists():
        pruefe_lambda_gegen_test(tabelle, pd.read_csv(bericht))

    art.verzeichnis_ausgabe(params).mkdir(parents=True, exist_ok=True)
    ziel_csv = art.pfad_ausgabe(params, art.LAMBDA_JE_KLASSE)
    tabelle.to_csv(ziel_csv, index=False)

    y = np.asarray(y_test)
    werte = {anzeigename(k): lam[y == k] for k in (int(Endpoint.NO_DEATH),
                                                   int(Endpoint.DEATH))}
    figur = plots.hist_lambda_je_klasse(werte)
    pfade = save_figure(figur, art.pfad_ausgabe(params, art.HIST_LAMBDA), daten=tabelle)
    plt.close(figur)
    return [ziel_csv, *pfade]


# ---------------------------------------------------------------------------
# Folgenlaengen je Klasse und Abdeckung der Notaufnahme
# ---------------------------------------------------------------------------
def verlaufskenngroessen(sequenz: PatientSequence) -> dict[str, int]:
    """Laenge, Kontaktmonate, kontaktfreie Monate und Kontaktphasen einer Folge.

    Kontaktphasen sind zusammenhaengende Abschnitte von CONTACT-Monaten. Weil jede Folge mit
    CONTACT beginnt und endet, ist die Zahl der Wechsel CONTACT -> NO_CONTACT gleich
    kontaktphasen - 1; Lambda haengt nur von diesen Groessen ab.
    """
    zustaende = [int(z) for z in sequenz.zustaende]
    kontakt = int(State.CONTACT)
    phasen = sum(1 for i, z in enumerate(zustaende)
                 if z == kontakt and (i == 0 or zustaende[i - 1] != kontakt))
    kontaktmonate = sum(1 for z in zustaende if z == kontakt)
    return {"laenge": len(zustaende), "kontaktmonate": kontaktmonate,
            "kontaktfreie_monate": len(zustaende) - kontaktmonate, "kontaktphasen": phasen}


def laengen_je_klasse(sequenzen: list[PatientSequence], labels: Sequence[int]) -> pd.DataFrame:
    """Aggregierte Verteilung der Verlaufskenngroessen je Klasse.

    Returns:
        Eine Zeile je Klasse und Kenngroesse mit klasse, klasse_en, kenngroesse, n,
        mittelwert, q05, q25, median, q75, q95. Nur aggregierte Werte (DUA).
    """
    werte = pd.DataFrame([verlaufskenngroessen(s) for s in sequenzen])
    werte["label"] = [int(label) for label in labels]
    zeilen = []
    for label in sorted(werte["label"].unique()):
        teil = werte[werte["label"] == label]
        for groesse in ("laenge", "kontaktmonate", "kontaktfreie_monate", "kontaktphasen"):
            reihe = teil[groesse]
            zeilen.append({"klasse": klassenname(label), "klasse_en": anzeigename(label),
                           "kenngroesse": groesse, "n": int(len(reihe)),
                           "mittelwert": float(reihe.mean()),
                           "q05": float(reihe.quantile(0.05)), "q25": float(reihe.quantile(0.25)),
                           "median": float(reihe.median()), "q75": float(reihe.quantile(0.75)),
                           "q95": float(reihe.quantile(0.95))})
    return pd.DataFrame(zeilen)


def run_laengen_je_klasse(params: Params) -> list[Path]:
    """Folgenlaenge und Kenngroessen je Klasse auf den Dev-Folgen (Abschnitt 6.5.4).

    Datenbasis sind die Dev-Folgen des persistierten Splits (wie beim finalen Training);
    der Testteil wird nicht verwendet. Abgelegt werden laengen_je_klasse.csv und die
    Boxplots (PNG + PDF + CSV).

    Returns:
        Pfade [csv, boxplot.png, boxplot.pdf, boxplot.csv].
    """
    split = lade_split(params)
    tabelle = laengen_je_klasse(split.dev_sequences, [int(label) for label in split.dev_labels])
    art.verzeichnis_ausgabe(params).mkdir(parents=True, exist_ok=True)
    ziel_csv = art.pfad_ausgabe(params, art.LAENGEN_JE_KLASSE)
    tabelle.to_csv(ziel_csv, index=False)
    figur = plots.plot_laengen_je_klasse(tabelle)
    pfade = save_figure(figur, art.pfad_ausgabe(params, art.BOX_LAENGEN), daten=tabelle)
    plt.close(figur)
    return [ziel_csv, *pfade]


def run_abdeckung_notaufnahme(params: Params) -> list[Path]:
    """Abbildung zur Abdeckung der Notaufnahme aus output/<exp>/abdeckung_notaufnahme.csv.

    Die CSV entsteht einmalig mit sql/abdeckung_notaufnahme.sql in der Datenbank (nur
    aggregierte Zahlen). Fehlt sie, meldet pandas den Pfad.
    """
    tabelle = pd.read_csv(art.pfad_ausgabe(params, art.ABDECKUNG_NOTAUFNAHME))
    figur = plots.plot_abdeckung_notaufnahme(tabelle)
    pfade = save_figure(figur, art.pfad_ausgabe(params, art.BAR_NOTAUFNAHME))
    plt.close(figur)
    return pfade


def _haeufigkeiten(werte: pd.Series, name: str) -> pd.DataFrame:
    """Haeufigkeitstabelle (Wert, Anzahl Patienten) als Daten hinter einem Histogramm."""
    zaehlung = pd.Series(werte).value_counts().sort_index()
    return pd.DataFrame({name: zaehlung.index, "anzahl_patienten": zaehlung.to_numpy()})
