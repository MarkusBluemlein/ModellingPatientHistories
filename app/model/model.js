window.MODELL = {
  "format": "markov-klassifikator",
  "_hinweis": "BEISPIELMODELL mit FIKTIVEN Werten (wie tests/beispielmodell.json). Das berechnete Modell bleibt lokal und wird ueber „Modell laden“ geoeffnet.",
  "zustandsraum": [
    "no_contact",
    "contact"
  ],
  "glaettung_alpha": 0.0,
  "klassen": [
    {
      "label": 0,
      "name": "no_death",
      "anfangsverteilung": [
        0.0,
        1.0
      ],
      "uebergangsmatrix": [
        [
          0.95,
          0.05
        ],
        [
          0.7,
          0.3
        ]
      ]
    },
    {
      "label": 1,
      "name": "death",
      "anfangsverteilung": [
        0.0,
        1.0
      ],
      "uebergangsmatrix": [
        [
          0.91,
          0.09
        ],
        [
          0.6,
          0.4
        ]
      ]
    }
  ]
};
