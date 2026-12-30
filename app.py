"""Erfundene Fähigkeiten: gehen sie auch weit? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein Lagerroboter erfindet sich ohne Auftrag 8 Fähigkeiten und wird nur dafür belohnt, dass man an seinem Standort erkennt, welche läuft. Verglichen wird
derselbe Lohn bei zwei Lernern (Startwerte 0 gegen Startwerte 42). Alle Ergebnisse sind vorberechnet (fae_daten.npz, Neuberechnung: tools/fae_erzeugen.py).

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import: gleiche Rundung auf jedem Rechner
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import streamlit as st

import fae_constants as C
import fae_evaluation as ev
from fae_layout import dunkles_design, kopf_css
from fae_pdf_export import bericht
from fae_presets import (
    init_session_state_defaults,
    load_permalink_settings,
    sidebar_presets,
    sync_query_params,
)
from fae_visualization import figur_enden, figur_fahrten, figur_verlauf
from fae_welt import Welt

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Erfundene Fähigkeiten: gehen sie auch weit? – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _daten():
    return ev.lade_daten()


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in fae_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🤹 Erfundene Fähigkeiten: gehen sie auch weit?")
st.markdown(
    """
Ein Lagerroboter ohne Auftrag soll sich **selbst Fähigkeiten beibringen**: acht verschiedene Verhaltensweisen. Ein Ziel gibt es nicht. Lohn gibt es dafür, dass man
an seinem Standort **erkennen kann, welche** davon gerade läuft (dazu belohnt das Lernverfahren etwas Abwechslung bei den Befehlen). Die Fachwelt nennt das *Skill Discovery*.

Mit genug Training werden die Fähigkeiten weitgehend unterscheidbar (2,6 bis 3 von 3 Bit). Aber **gehen sie auch weit**, sodass man mit ihnen irgendwohin kommt? Verglichen wird derselbe Lohn bei einem
**vorsichtigen** und einem **optimistischen** Lerner. Weiter unten: die **Kernfrage**, der Verlauf über das Training, **Wo die Annahmen enden** und die
**Mathematische Formulierung**.
"""
)
st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    lerner = st.radio("Lerner", list(C.LERNER_NAMEN), format_func=C.LERNER_NAMEN.get, key="lerner_wahl",
                      help="Beide bekommen denselben Lohn und lernen nach derselben Regel. Sie unterscheiden sich nur darin, womit ihre Tabelle beginnt. "
                           "Hohe Startwerte lassen Unbekanntes vielversprechend aussehen, also probiert der Lerner es aus.")
    rutschen = st.radio("Rutschen", list(C.RUTSCHEN), format_func=C.RUTSCHEN_NAMEN.get, key="rutschen_wahl",
                        help="Ein gerutschter Fahrbefehl führt in eine der drei anderen Richtungen. „Stehen“ rutscht nie.")
    schritte = st.select_slider("Trainingsschritte", options=C.MARKEN, format_func=ev.zahl, key="schritte_wahl",
                                help="Gefahren wird in Stücken zu 20 Schritten ab dem Start.")
    lauf = st.select_slider("Gezeigter Lauf", options=list(range(1, C.LAEUFE + 1)), key="lauf_wahl",
                            help="Zehn Läufe mit verschiedenen Zufallszahlen. Die Karten zeigen einen, die Kennzahlen das Mittel über alle zehn.")

schritte, lauf = int(schritte), int(lauf)
sync_query_params({"lerner_wahl": lerner, "rutschen_wahl": rutschen, "schritte_wahl": schritte, "lauf_wahl": lauf})
daten = _daten()
w = Welt(C.RUTSCHEN[rutschen])
m = ev.mittel(daten, rutschen, lerner, schritte)
einzel = ev.je_lauf(daten, rutschen, lerner, schritte)[lauf - 1]

with st.expander("So funktioniert das Erfinden von Fähigkeiten", expanded=True):
    st.markdown(
        """
1. Vor jeder Fahrt wird eine von **8 Fähigkeiten** gezogen. Die Fahrt beginnt am Start **S** und dauert 20 Befehle (hoch, runter, links, rechts, stehen).
2. Ein **Erkenner** zählt mit, welche Fähigkeit wie oft auf welchem Feld war.
3. Der **Lohn** nach jedem Schritt ist hoch, wenn man aus dem neuen Feld gut auf die Fähigkeit schließen kann. Ein Ziel oder einen Auftrag gibt es nicht.
4. Der Lerner führt je Fähigkeit eine Tabelle: Wie gut ist welcher Befehl auf welchem Feld? Er wählt bevorzugt Befehle mit hohem Wert, weicht aber zufällig ab.

**Vorsichtig:** Die Tabelle beginnt bei 0. **Optimistisch:** Sie beginnt bei 42, etwas über dem höchsten Erkennungslohn einer Fahrt (20 · ln 8 ≈ 41,6). Was noch
nicht ausprobiert wurde, sieht dann meist besser aus als das Bekannte.
        """
    )

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
st.markdown(f"**{C.LERNER_NAMEN[lerner]}** nach **{ev.zahl(schritte)} Schritten**, Rutschen: {C.RUTSCHEN_NAMEN[rutschen]}. Mittel über {C.LAEUFE} Läufe.")
m1, m2, m3 = st.columns(3)
m1.metric("Unterscheidbar", f"{ev.komma(m['bit'], 2)} von 3 Bit", help="3 Bit: am Endfeld lässt sich jede der 8 Fähigkeiten sicher erkennen. 0 Bit: gar nicht.")
m2.metric("Endfeld vom Start", f"{ev.komma(m['weit'])} Schritte", help="Fahrschritte vom Start bis zu dem Feld, auf dem eine Fahrt endet, im Mittel.")
m3.metric("Restweg zu einem Ziel", f"{ev.komma(m['rest'], 2)} Schritte", delta=f"{ev.komma(m['rest'] - C.OHNE_FAEHIGKEITEN, 2)} gegen keine Fähigkeit", delta_color="inverse",
          help="Irgendein Feld der Halle ist das Ziel. Man wählt die dafür beste Fähigkeit, lässt sie laufen und fährt den Rest selbst. Gezählt wird der kürzeste Weg ohne Rutschen; "
               "mit Rutschen braucht man dafür mehr Befehle. Ohne Fähigkeiten sind es ab dem Start "
               f"{ev.komma(C.OHNE_FAEHIGKEITEN, 2)} Schritte.")

links, rechts = st.columns(2)
zellen = w.zellen
with links:
    st.plotly_chart(figur_fahrten(zellen, ev.fahrten(daten, rutschen, lerner, schritte, lauf)), width="stretch", key="bild_fahrten")
    st.caption(f"Je Fähigkeit eine Beispielfahrt aus Lauf {lauf} (eine Farbe je Fähigkeit), der Punkt ist ihr Ende. Gelb: die Tore.")
with rechts:
    st.plotly_chart(figur_enden(zellen, ev.enden(daten, rutschen, lerner, schritte, lauf)), width="stretch", key="bild_enden")
    st.caption(f"Wo Fähigkeiten enden (Lauf {lauf}): Farbe der Fähigkeit, die dort am häufigsten endet; je kräftiger, desto öfter. "
               f"In diesem Lauf: {ev.komma(float(einzel[0]), 2)} Bit, Restweg {ev.komma(float(einzel[2]), 2)}.")
pdf_bereich = st.container()

st.markdown("---")

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Gehen die Fähigkeiten weit?")
verdikte = [ev.verdict_stand(m, schritte),
            ev.verdict_vergleich(ev.mittel(daten, rutschen, "vorsichtig", schritte), ev.mittel(daten, rutschen, "optimistisch", schritte), schritte)]
for art, text in verdikte:
    getattr(st, art)(text)

st.markdown("---")

# --- Experiment ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wie viel Training braucht das?")
kurven = {name: ev.kurve(daten, rutschen, name) for name in C.LERNER_NAMEN}
links, rechts = st.columns(2)
with links:
    st.plotly_chart(figur_verlauf(kurven, "rest", "Restweg (Schritte)", schritte, bezug=C.OHNE_FAEHIGKEITEN), width="stretch", key="bild_rest")
    st.caption("Restweg zu einem beliebigen Ziel: je kleiner, desto besser decken die Endfelder die Halle ab.")
with rechts:
    st.plotly_chart(figur_verlauf(kurven, "bit", "unterscheidbar (Bit)", schritte), width="stretch", key="bild_bit")
    st.caption("Wie gut man am Endfeld die Fähigkeit erkennt (höchstens 3 Bit).")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
g5 = {name: ev.mittel(daten, "oft", name, C.MARKEN[-1], seed=C.SEED_GEGEN) for name in C.LERNER_NAMEN}
h5 = {name: ev.mittel(daten, "oft", name, C.MARKEN[-1]) for name in C.LERNER_NAMEN}
st.markdown(
    f"""
| Annahme | Was das bedeutet |
|---|---|
| **Tabelle statt neuronalem Netz** | Jedes Feld hat eigene Werte. Ob hohe Startwerte bei Netzen oder in großen Welten dasselbe leisten, ist hier nicht gemessen. |
| **Optimismus kostet Training** | Er probiert zunächst viel Unbekanntes aus. Beim Restweg liegt er ohne Rutschen ab 200 000 Schritten vorn (beim vorsichtigen ändert sich der Restweg ab 20 000 um weniger als 0,1), mit Rutschen bei 500 000 im Mittel nur knapp und ab 1 Million deutlich. |
| **Ein zweiter Zufalls-Seed** | Mit Rutschen, 3 Millionen Schritte: Restweg {ev.komma(h5['optimistisch']['rest'], 2)} (Seed {C.SEED}) und {ev.komma(g5['optimistisch']['rest'], 2)} (Seed {C.SEED_GEGEN}) beim optimistischen, {ev.komma(h5['vorsichtig']['rest'], 2)} und {ev.komma(g5['vorsichtig']['rest'], 2)} beim vorsichtigen Lerner. |
| **Nur eine Stärke der Zufallswahl** | Gerechnet mit alpha = {ev.komma(C.ALPHA, 1)} für das gelegentliche Abweichen vom besten Befehl. Andere Werte sind in dieser Demo nicht gespeichert. |
| **Unterscheidbar verlangt keine Weite** | Das ist bekannt: Schon die Arbeit, von der der Lohn stammt, schreibt, ein kleiner Unterschied mache Fähigkeiten unterscheidbar, aber nicht unbedingt in sinnvoller Weise vielfältig. |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist die Halle, ein Start und die Zahl der Fähigkeiten. Gesucht ist je Fähigkeit eine Fahrweise, die man am besuchten Feld wiedererkennt.

| Symbol | Bedeutung |
|---|---|
| $z$ | die Fähigkeit, eine von $K = 8$, gleich wahrscheinlich |
| $s$, $a$, $s'$ | Feld, Befehl, Folgefeld |
| $N(z, s)$ | wie oft Fähigkeit $z$ auf Feld $s$ war (beginnt bei 1) |
| $Q_z(s, a)$ | Wert des Befehls $a$ auf Feld $s$ für Fähigkeit $z$ |
| $\alpha$ | Gewicht der Zufallswahl, hier 0,5 |

**Lohn:** $r = \log q(z \mid s') - \log \tfrac{1}{K}$ mit $q(z \mid s') = N(z, s') / \sum_{z'} N(z', s')$ (natürlicher Logarithmus).

**Befehlswahl:** $\pi_z(a \mid s) \propto \exp(Q_z(s, a) / \alpha)$.

**Lernen:** $Q_z(s, a) \leftarrow Q_z(s, a) + 0{,}1 \left( r + 0{,}95 \cdot \alpha \log \sum_{a'} \exp(Q_z(s', a') / \alpha) - Q_z(s, a) \right)$.

**Kennzahlen:** Aus den Befehlswahrscheinlichkeiten wird für jede Fähigkeit exakt die Verteilung des Endfelds gerechnet. *Unterscheidbar* ist die wechselseitige Information
zwischen Fähigkeit und Endfeld in Bit; *Restweg* ist, gemittelt über alle 104 Zielfelder, die kleinste erwartete Weglänge (kürzester Weg, ohne Rutschen gerechnet) vom Endfeld einer Fähigkeit zum Ziel.
        """
    )
    st.markdown(
        """
**Literatur.** B. Eysenbach, A. Gupta, J. Ibarz, S. Levine: *Diversity is All You Need*, arXiv 1802.06070 (gelesen: Einleitung, Verfahren und der Beginn der Experimente). Von dort stammt der Lohn;
das Lernverfahren dort ist ein anderes (neuronale Netze).
        """
    )

with pdf_bereich:
    zeilen_pdf = [("Lerner", C.LERNER_NAMEN[lerner]), ("Rutschen", C.RUTSCHEN_NAMEN[rutschen]), ("Trainingsschritte", ev.zahl(schritte)),
                  ("Unterscheidbar (Bit von 3, Mittel)", ev.komma(m["bit"], 2)), ("Endfeld vom Start (Schritte, Mittel)", ev.komma(m["weit"])),
                  ("Restweg zu einem Ziel (Schritte, Mittel)", ev.komma(m["rest"], 2)), ("Restweg ohne Fähigkeiten", ev.komma(C.OHNE_FAEHIGKEITEN, 2))]
    stand = (lerner, rutschen, schritte)
    if st.button("📄 PDF erstellen", key="pdf_knopf"):
        st.session_state["pdf"] = (bericht("Erfundene Fähigkeiten: gehen sie auch weit?", zeilen_pdf, [t for _, t in verdikte]), stand)
    if st.session_state.get("pdf", (None, None))[1] == stand:
        st.download_button("📥 PDF herunterladen", st.session_state["pdf"][0], file_name="faehigkeiten.pdf", mime="application/pdf", key="pdf_laden")

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
