# Demonstrations-App: Markov-Ketten-Klassifikator

Diese Webseite zeigt, wie der Markov-Ketten-Klassifikator aus der Masterarbeit
„Modelling Long-Term Patient Histories With MIMIC-IV“ einen monatlichen Verlauf bewertet. Sie läuft vollständig im
Browser: Sie lädt ein Modell (veröffentlicht ist ein Beispielmodell mit fiktiven Werten), nimmt einen per Klick zusammengestellten Verlauf
entgegen und berechnet daraus die Log-Likelihood je Kette, den Log-Likelihood-Quotienten Λ und
die Entscheidung.

Die App **trainiert nichts**, **sendet nichts** und **speichert nichts**. Sie enthält keine
Patientendaten, sondern nur das Modell: je Endpunkt die Anfangsverteilung π und die
Übergangsmatrix P (aggregierte Wahrscheinlichkeiten).

## Was die App zeigt

- **Eingabe:** ein Verlauf aus Monatszuständen *Kontakt* (k, Code CONTACT) und *kontaktfrei* (f, Code
  NO_CONTACT), z. B. `kkfffk`.
  Nach dem Regelwerk der Arbeit beginnt und endet jeder Verlauf mit einem Kontaktmonat
  (erster und letzter erfasster Kontakt).
- **Ergebnis:** Log-Likelihood ℓ unter der Kette NO_DEATH (kein dokumentierter Tod) und unter der
  Kette DEATH (dokumentierter Tod im Beobachtungszeitraum), Λ = ℓ(DEATH) − ℓ(NO_DEATH) und die
  Entscheidung (Λ > 0 ⇒ DEATH, sonst NO_DEATH).
- **Erklärung:** Zerlegung von Λ nach Übergängen (Λ = Σ nᵢⱼ · wᵢⱼ mit
  wᵢⱼ = ln(pᵢⱼ DEATH / pᵢⱼ NO_DEATH)) sowie π, P, erwartete Verweildauern und
  Gewichtsmatrix beider Ketten.

## Was die App nicht zeigt

- **Λ ist keine Sterbewahrscheinlichkeit.** Der Klassifikator vergleicht zwei Likelihoods
  ohne Klassenhäufigkeiten (kein Klassenprior) und liefert keine Wahrscheinlichkeit für den
  Endpunkt.
- **Die Zustände sind Datenzustände.** „Kontakt“ heißt: mindestens ein erfasster Kontakt
  (Notaufnahme, Krankenhaus, Intensivstation) im Monat; „kontaktfrei“ heißt: kein erfasster
  Kontakt. Es handelt sich nicht um medizinische Diagnosen.
- **Geltungsbereich:** Die Ketten wurden aus Verläufen mit mindestens drei Monatszuständen
  geschätzt. Kürzere Verläufe nimmt die App an, weist aber darauf hin.
- Die App ist eine **Demonstration**, kein Werkzeug für klinische Entscheidungen.

## Inhalt

    app/
    ├── markov-klassifikator.html   Seite
    ├── css/style.css               Gestaltung
    ├── js/modell.js                Rechenkern (Validierung, ℓ, Λ, Zerlegung), ohne Bedienoberfläche
    ├── js/app.js                   Bedienoberfläche
    ├── model/model.json            Beispielmodell mit fiktiven Werten (Werte wie tests/beispielmodell.json)
    ├── model/model.js              dasselbe Beispielmodell als Skript (wird beim Start zuerst verwendet)
    ├── tests/selbsttest.js         Selbsttest des Rechenkerns (Node.js)
    ├── tests/beispielmodell.json   Beispielmodell mit fiktiven Werten (nur für den Selbsttest)
    ├── tests/testfaelle.json       Erwartungswerte zum Beispielmodell (aus der Python-Implementierung)
    └── README.md

## Starten

**Mit lokalem Server:**

    cd app
    python -m http.server 8000
    # im Browser: http://localhost:8000/markov-klassifikator.html

**Ohne Server:** `markov-klassifikator.html` im Browser öffnen.

In beiden Fällen verwendet die App das Beispielmodell aus `model/model.js`; nur wenn diese Datei fehlt,
lädt sie mit lokalem Server `model/model.json`. Über „Modell laden“ lässt sich jederzeit eine andere
Modelldatei wählen.

## Bedienung

1. Verlauf zusammenstellen: Schaltflächen „Kontakt“ und „kontaktfrei“, „Letzten Monat entfernen“,
   „Verlauf zurücksetzen“, oder den Verlauf als Zeichenfolge eingeben (`kkfffk`, Eingabetaste).
2. Hinweise beachten: Beginn und Ende mit Kontakt, mindestens drei Monatszustände. Die
   Hinweise blockieren die Berechnung nicht.
3. „Prüfe den aktuellen Verlauf“ zeigt Entscheidung, ℓ je Kette, Λ, die Zerlegung von Λ und
   die Modellparameter.

## Eigenes Modell verwenden

Veröffentlicht ist nur das Beispielmodell. Das Modell der Hauptanalyse entsteht im Python-Paket
(`python -m mph.pipeline`, Datei `output/<experiment>/markov_klassifikator.json`) und bleibt lokal: Es liegt
in `modell/`, das `.gitignore` ausschließt. Es wird nicht nach `app/model/` kopiert, sondern in der App über
„Modell laden“ geöffnet.

Die App prüft das Modell beim Laden wie die Python-Implementierung (Formatkennung,
Zustandsraum {no_contact, contact}, mindestens zwei Klassen, Verteilungen und Zeilensummen gleich 1)
und meldet Abweichungen.

## Selbsttest

    cd app
    node tests/selbsttest.js
    # erwartet: „Selbsttest bestanden: 8 Testfälle + 3 Validierungsfälle.“

Der Selbsttest rechnet mit dem Beispielmodell in `tests/` und vergleicht mit Werten aus der
Python-Implementierung (Abweichung < 10⁻¹²). Für das berechnete Modell wurde lokal zusätzlich eine
Gegenprobe mit `DiscreteMarkovChain.log_likelihood` und `MarkovLogLikelihoodClassifier.predict`
durchgeführt.

## Lizenz

MIT-Lizenz wie das Repository (siehe `../LICENSE`).
