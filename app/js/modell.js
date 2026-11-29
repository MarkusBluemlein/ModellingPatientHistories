/* =======================
   Programm: js/modell.js
   Datum: 20261105-0900
   Thema: Rechenkern der Demonstrations-App – Markov-Ketten-Klassifikator (Modell-JSON)
   Annahmen: Modell-JSON mit Formatkennung "markov-klassifikator" wie von save_model_json
             (mph/pipeline/run.py) geschrieben; Zustandsraum [no_contact, contact]; je Klasse
             Anfangsverteilung pi und Uebergangsmatrix P. Rechenlogik identisch zu
             DiscreteMarkovChain.log_likelihood und MarkovLogLikelihoodClassifier.predict.
             Reine Funktionen ohne DOM-Zugriff, damit sie auch unter Node testbar sind.
   ======================= */
"use strict";

(function (global) {
  const MODELL_FORMAT = "markov-klassifikator";
  const ZUSTANDSRAUM = ["no_contact", "contact"];
  const NO_CONTACT = 0;
  const CONTACT = 1;

  /** ln(p) mit ln(0) = -Infinity (wie _log in markov_chain.py). */
  function ln(p) {
    return p > 0 ? Math.log(p) : -Infinity;
  }

  /** Entspricht np.isclose(summe, 1.0) mit rtol = 1e-5, atol = 1e-8. */
  function nahe1(x) {
    return Math.abs(x - 1.0) <= 1e-8 + 1e-5 * 1.0;
  }

  function pruefeVerteilung(werte, bezeichnung) {
    if (!Array.isArray(werte) || !werte.every((v) => typeof v === "number" && isFinite(v) && v >= 0)) {
      throw new Error(`${bezeichnung}: Werte müssen endlich und ≥ 0 sein.`);
    }
    const summe = werte.reduce((a, b) => a + b, 0);
    if (!nahe1(summe)) {
      throw new Error(`${bezeichnung}: Summe ${summe.toFixed(6)} ≠ 1.`);
    }
  }

  /**
   * Validiert das Modell-JSON wie _validiere_modell_json in run.py und liefert ein
   * normalisiertes Modell (Klassen nach Label sortiert). Wirft Error bei Verstößen.
   */
  function validiereModell(inhalt) {
    if (!inhalt || inhalt.format !== MODELL_FORMAT) {
      throw new Error(`Unerwartetes Modell-Format: ${inhalt && inhalt.format} (erwartet ${MODELL_FORMAT}).`);
    }
    if (JSON.stringify(inhalt.zustandsraum) !== JSON.stringify(ZUSTANDSRAUM)) {
      throw new Error(`Zustandsraum weicht ab (erwartet ${JSON.stringify(ZUSTANDSRAUM)}).`);
    }
    const klassen = Array.isArray(inhalt.klassen) ? inhalt.klassen : [];
    const labels = klassen.map((k) => k.label);
    if (klassen.length < 2 || new Set(labels).size !== labels.length) {
      throw new Error("Modell braucht mindestens zwei Klassen mit eindeutigem Label.");
    }
    const n = ZUSTANDSRAUM.length;
    for (const k of klassen) {
      const name = `Klasse ${k.label}`;
      if (!Array.isArray(k.anfangsverteilung) || k.anfangsverteilung.length !== n) {
        throw new Error(`${name}: Anfangsverteilung muss Länge ${n} haben.`);
      }
      pruefeVerteilung(k.anfangsverteilung, `${name}, Anfangsverteilung`);
      const m = k.uebergangsmatrix;
      if (!Array.isArray(m) || m.length !== n || !m.every((z) => Array.isArray(z) && z.length === n)) {
        throw new Error(`${name}: Übergangsmatrix muss die Form ${n} × ${n} haben.`);
      }
      m.forEach((zeile, i) => pruefeVerteilung(zeile, `${name}, Zeile ${ZUSTANDSRAUM[i]}`));
    }
    const alpha = typeof inhalt.glaettung_alpha === "number" ? inhalt.glaettung_alpha : 0.0;
    return {
      format: inhalt.format,
      alpha,
      klassen: klassen
        .map((k) => ({
          label: Number(k.label),
          name: String(k.name || `klasse_${k.label}`),
          pi: k.anfangsverteilung.slice(),
          P: k.uebergangsmatrix.map((z) => z.slice()),
        }))
        .sort((a, b) => a.label - b.label),
    };
  }

  /** Log-Likelihood: ln pi(s_1) + Summe ln p(s_t -> s_t+1). Leere Folge ist unzulässig. */
  function logLikelihood(klasse, folge) {
    if (!folge.length) throw new Error("Leere Sequenz hat keine Log-Likelihood.");
    let wert = ln(klasse.pi[folge[0]]);
    for (let t = 0; t < folge.length - 1; t++) {
      wert += ln(klasse.P[folge[t]][folge[t + 1]]);
    }
    return wert;
  }

  /** Übergangszählungen n_ij einer Folge (2 × 2). */
  function uebergangsZaehlungen(folge) {
    const n = [[0, 0], [0, 0]];
    for (let t = 0; t < folge.length - 1; t++) n[folge[t]][folge[t + 1]] += 1;
    return n;
  }

  /**
   * Klassifiziert eine Folge wie MarkovLogLikelihoodClassifier.predict:
   * größte Log-Likelihood gewinnt; Gleichstand und „unter allen Ketten unmöglich“
   * -> Klasse mit dem kleinsten Label (NO_DEATH). Bei genau zwei Klassen
   * zusätzlich Lambda = l_1 - l_0 (NaN, wenn beide -inf).
   */
  function klassifiziere(modell, folge) {
    const ll = modell.klassen.map((k) => logLikelihood(k, folge));
    const unentscheidbar = ll.every((v) => v === -Infinity);
    let beste = 0;
    if (!unentscheidbar) {
      for (let i = 1; i < ll.length; i++) if (ll[i] > ll[beste]) beste = i; // strikt: Gleichstand -> kleineres Label
    }
    let lambda = null;
    if (modell.klassen.length === 2) {
      lambda = unentscheidbar ? NaN : ll[1] - ll[0];
    }
    return { logLikelihoods: ll, lambda, unentscheidbar, entscheidung: modell.klassen[beste] };
  }

  /** Gewicht w = ln(a / b) mit den Grenzfällen für Nullwahrscheinlichkeiten. */
  function gewicht(pv, pg) {
    if (pv > 0 && pg > 0) return Math.log(pv / pg);
    if (pv > 0) return Infinity;
    if (pg > 0) return -Infinity;
    return NaN; // in beiden Ketten unmöglich
  }

  /**
   * Zerlegung von Lambda nach Übergängen (nur zwei Klassen):
   * Lambda = [ln pi_1(s_1) - ln pi_0(s_1)] + Summe_ij n_ij * w_ij,  w_ij = ln(p1_ij / p0_ij).
   * Übergänge, die in der Folge nicht vorkommen (n_ij = 0), tragen 0 bei.
   */
  function zerlegeLambda(modell, folge) {
    if (modell.klassen.length !== 2 || !folge.length) return null;
    const [k0, k1] = modell.klassen;
    const n = uebergangsZaehlungen(folge);
    const zeilen = [];
    const start = folge[0];
    const wStart = gewicht(k1.pi[start], k0.pi[start]);
    zeilen.push({ art: "start", von: start, nach: null, anzahl: 1, gewicht: wStart, beitrag: wStart });
    for (let i = 0; i < 2; i++) {
      for (let j = 0; j < 2; j++) {
        const w = gewicht(k1.P[i][j], k0.P[i][j]);
        zeilen.push({ art: "uebergang", von: i, nach: j, anzahl: n[i][j], gewicht: w,
          beitrag: n[i][j] === 0 ? 0 : n[i][j] * w });
      }
    }
    return zeilen;
  }

  /** Gewichtsmatrix W = ln(P_1 / P_0) für die Modellanzeige. */
  function gewichtsMatrix(modell) {
    if (modell.klassen.length !== 2) return null;
    const [k0, k1] = modell.klassen;
    return [0, 1].map((i) => [0, 1].map((j) => gewicht(k1.P[i][j], k0.P[i][j])));
  }

  /** Erwartete Verweildauer 1 / (1 - p_ii) in Monaten (geometrische Verweildauer). */
  function verweildauer(klasse, i) {
    const bleib = klasse.P[i][i];
    return bleib < 1 ? 1 / (1 - bleib) : Infinity;
  }

  /** Text "kkfk" bzw. "K F F K" -> Folge [1,1,0,1] (k = Kontakt, f = kontaktfrei); null bei ungültigen Zeichen. */
  function parseFolge(text) {
    const zeichen = String(text).toLowerCase().replace(/[\s,;\-_.]/g, "");
    if (!/^[fk]*$/.test(zeichen)) return null;
    return Array.from(zeichen, (c) => (c === "k" ? CONTACT : NO_CONTACT));
  }

  const api = {
    MODELL_FORMAT, ZUSTANDSRAUM, NO_CONTACT, CONTACT,
    validiereModell, logLikelihood, uebergangsZaehlungen, klassifiziere,
    zerlegeLambda, gewichtsMatrix, verweildauer, parseFolge,
  };
  global.MarkovModell = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
