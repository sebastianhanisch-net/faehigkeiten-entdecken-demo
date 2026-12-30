# Erfundene Fähigkeiten: gehen sie auch weit? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-faehigkeiten-entdecken-demo.streamlit.app/)**

Ein Lagerroboter **ohne Auftrag** bringt sich acht Fähigkeiten bei. Ein Ziel gibt es nicht: Lohn gibt es dafür, dass man an seinem Standort erkennt, welche gerade läuft
(*Skill Discovery*; das Lernverfahren belohnt außerdem etwas Abwechslung bei den Befehlen). Lager mit vier Räumen (104 Felder, vier Tore), Fahrten von 20 Befehlen ab einem festen Start. Alles ist **simuliert**. Teil der
Konzepte-Demos für die Website „Sebastian Hanisch – Operations Research und Machine Learning“.

## Warum dieses Problem

Fähigkeiten, die ohne Belohnung entstehen, sollen später nützen, etwa um irgendein Ziel schnell zu erreichen. Der Lohn verlangt aber nur, dass man sie
unterscheiden kann. Dafür genügen schon wenige Schritte Abstand.

**Kernaussage:** Derselbe Lohn liefert hier nahe oder weite Fähigkeiten, je nachdem, wie der Lerner erkundet. Ein Lerner mit Startwerten 0 macht sie dicht am Start
unterscheidbar; einer mit Startwerten 42 (etwas über dem höchsten Erkennungslohn einer Fahrt, 20 · ln 8 ≈ 41,6) findet weit entfernte, braucht dafür aber viel mehr Training.

## Modell

- **Halle:** Grundriss nach Sutton, Precup, Singh (1999). Start oben links im Raum (Zeile 3, Spalte 3).
- **Befehle:** hoch, rechts, runter, links, stehen. Ein Fahrbefehl rutscht mit Wahrscheinlichkeit p (0 oder 1/3) in eine der drei anderen Richtungen, „stehen“ nie.
- **Fähigkeiten:** K = 8, eine wird je Fahrt gleichverteilt gezogen.
- **Lohn je Schritt:** log q(z | Feld) − log(1/K); q aus den bisherigen Zählungen (je Feld und Fähigkeit 1 vorab).
- **Lerner:** tabellarisches weiches Q-Lernen (Lernrate 0,1, Abzinsung 0,95, Gewicht der Zufallswahl 0,5).

## Methodik

Je 10 Läufe mit dem Zufalls-Seed 7 (Gegenprobe: Seed 11), ausgewertet an zehn Marken bis 3 Millionen Schritte, gespeichert in `fae_daten.npz`
(`python tools/fae_erzeugen.py`, rund eine halbe Stunde mit 8 Prozessen). Aus den Befehlswahrscheinlichkeiten wird je Fähigkeit die Verteilung des Endfelds
**exakt** gerechnet. Kennzahlen: **unterscheidbar** (wechselseitige Information zwischen Fähigkeit und Endfeld, höchstens 3 Bit), **Endfeld vom Start**
(Fahrschritte), **Restweg** (Ziel irgendein Feld: die dafür beste Fähigkeit, erwartete Weglänge von ihrem Endfeld zum Ziel, als kürzester Weg **ohne Rutschen** gerechnet).

## Befunde (Mittel über 10 Läufe, Seed 7)

| Rutschen | Lerner | Schritte | unterscheidbar (Bit) | Endfeld vom Start | Restweg |
|---|---|---|---|---|---|
| nie | Startwert 0 | 500 000 | 2,87 | 1,61 | 6,38 |
| nie | Startwert 42 | 500 000 | 3,00 | 8,94 | 2,73 |
| 1 von 3 | Startwert 0 | 500 000 | 2,76 | 1,56 | 6,71 |
| 1 von 3 | Startwert 42 | 500 000 | 0,19 | 6,25 | 6,49 |
| 1 von 3 | Startwert 0 | 3 000 000 | 2,76 | 1,55 | 6,71 |
| 1 von 3 | Startwert 42 | 3 000 000 | 2,57 | 5,25 | 3,44 |

Zum Vergleich: ohne Fähigkeiten ist der Weg vom Start zum Ziel im Mittel 7,63 Schritte (ohne Rutschen); acht gezielt gewählte, in 20 Schritten erreichbare Felder kämen auf 1,77
(gierig gewählt und durch Tauschen verbessert, nicht als Bestwahl bewiesen).

**Restweg über das Training:**

| Rutschen, Lerner | 20 000 | 100 000 | 200 000 | 500 000 | 1 Mio. | 3 Mio. |
|---|---|---|---|---|---|---|
| nie, Startwert 0 | 6,38 | 6,38 | 6,38 | 6,38 | 6,38 | 6,38 |
| nie, Startwert 42 | 7,91 | 6,64 | 4,86 | 2,73 | 2,72 | 2,72 |
| 1 von 3, Startwert 0 | 6,77 | 6,72 | 6,72 | 6,71 | 6,71 | 6,71 |
| 1 von 3, Startwert 42 | 8,22 | 7,95 | 7,58 | 6,49 | 5,16 | 3,44 |

* Beim Lerner mit Startwert 0 ändert sich der Restweg ab 20 000 Schritten um weniger als 0,1: mehr Training (bis 3 Millionen) verbessert ihn kaum (beide Seeds).
* Der optimistische liegt beim Restweg ohne Rutschen ab 200 000 Schritten vorn. Mit Rutschen ist der Vorsprung bei 500 000 knapp (im Mittel 0,23 bei Seed 7, 0,35 bei
  Seed 11; die Läufe überlappen), ab 1 Million deutlich.
* **Zweiter Seed (11):** ohne Rutschen bei 500 000 Schritten Restweg 6,32 gegen 2,90, mit Rutschen bei 3 Millionen 6,75 gegen 3,30.

## Ehrliche Grenzen

- Tabelle statt neuronalem Netz. Ob hohe Startwerte bei Netzen oder in großen Welten dasselbe leisten, ist hier nicht gemessen.
- Die Aussage „unterscheidbar verlangt keine Weite“ ist **nicht neu**: Eysenbach und Mitautoren schreiben selbst, ein kleiner Unterschied mache Fähigkeiten
  unterscheidbar, aber nicht unbedingt in sinnvoller Weise vielfältig. Diese Demo zeigt es an einem kleinen Fall mit exakter Auswertung.
- Gerechnet mit einem Gewicht der Zufallswahl von 0,5 und einer festen Lernrate.
- Mit Rutschen ist der Restweg keine Zahl von Befehlen: Um die Weglänge zurückzulegen, braucht man mehr.
- Die Demo sagt nicht, dass Skill Discovery allgemein nah am Start bleibt.

## Literatur

- B. Eysenbach, A. Gupta, J. Ibarz, S. Levine: *Diversity is All You Need*, arXiv 1802.06070. Gelesen: Einleitung, Verfahren und der Beginn der Experimente. Von dort stammt der Lohn; das Lernverfahren dort ist ein anderes.
- R. S. Sutton, D. Precup, S. Singh: *Between MDPs and semi-MDPs*, Artificial Intelligence 112, 1999 (nur der Grundriss).

## Tests

`tests/test_claims.py` prüft die Zahlen dieser README gegen `fae_daten.npz` und rechnet die ersten 1 000 Schritte neu. Dazu: Handrechnung am Gang aus fünf Feldern
(`test_algorithm.py`), zweite Rechenwege für Lerner, Endfelder und Weglängen (`test_oracle_faehigkeiten_entdecken.py`), Verdikte, Randfälle, Presets, AppTest,
Layout, Footer, Laufzeit-Importe und `modul_frisch`.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `fae_welt.py`, `fae_algorithm.py`, `fae_kennzahlen.py`, `fae_rng.py` | Halle, Lerner, Kennzahlen, Zufall (SplitMix64) |
| `fae_daten.npz`, `tools/fae_erzeugen.py` | gespeicherte Ergebnisse und ihre Erzeugung |
| `fae_evaluation.py` | Mittel über die Läufe, Verdikte |
| `fae_constants.py`, `fae_presets.py` | Regler-Werte, Presets, Permalink |
| `fae_visualization.py`, `fae_layout.py`, `fae_pdf_export.py` | Abbildungen, fester Kopf, PDF |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit- und Testbibliotheken |
| `.streamlit/config.toml`, `.github/workflows/tests.yml`, `.gitignore` | Einstellungen und CI |

## Bewusst nicht umgesetzt

- Kein Lernen in der App: die Läufe bis 3 Millionen Schritte sind vorberechnet.
- Kein fest vorgegebener Erkenner und keine anderen Verfahren zum Erfinden von Fähigkeiten.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
