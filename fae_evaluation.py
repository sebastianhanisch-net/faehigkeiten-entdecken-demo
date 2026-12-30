"""Gespeicherte Ergebnisse lesen, Mittel über die Läufe, Verdikte als reine Funktionen (Art, Text)."""

from pathlib import Path

import numpy as np

import fae_constants as C

DATEI = Path(__file__).resolve().parent / "fae_daten.npz"
UNTERSCHEIDBAR = 2.5      # Bit von 3: ab hier "unterscheidbar"
NAH = 4.0                 # Fahrschritte Restweg: darüber "nah am Start"
UNTERWEGS = 3.0           # Fahrschritte vom Start: ab hier schwärmt der Lerner aus


def lade_daten():
    with np.load(DATEI) as f:
        return {name: f[name] for name in f.files}


def marken(daten):
    return [int(x) for x in daten["marken"]]


def je_lauf(daten, rutschen, lerner, schritte, seed=C.SEED):
    """(Läufe, 3): unterscheidbar (Bit), Endfeld vom Start, Restweg."""
    return daten[f"zahlen_{rutschen}_{lerner}_{seed}"][marken(daten).index(schritte)]


def mittel(daten, rutschen, lerner, schritte, seed=C.SEED):
    z = je_lauf(daten, rutschen, lerner, schritte, seed).mean(0)
    return {"bit": float(z[0]), "weit": float(z[1]), "rest": float(z[2])}


def kurve(daten, rutschen, lerner, seed=C.SEED):
    """{Schritte: Mittel} über alle Marken."""
    return {t: mittel(daten, rutschen, lerner, t, seed) for t in marken(daten)}


def enden(daten, rutschen, lerner, schritte, lauf):
    """(K, S): Endfeld-Verteilung je Fähigkeit; lauf ab 1."""
    return daten[f"enden_{rutschen}_{lerner}_{C.SEED}"][marken(daten).index(schritte), lauf - 1]


def fahrten(daten, rutschen, lerner, schritte, lauf):
    """(K, T + 1): eine Beispielfahrt je Fähigkeit; lauf ab 1."""
    return daten[f"fahrten_{rutschen}_{lerner}_{C.SEED}"][marken(daten).index(schritte), lauf - 1]


def komma(x, stellen=1):
    return f"{x:.{stellen}f}".replace(".", ",")


def zahl(t):
    return f"{int(t):,}".replace(",", " ")


def verdict_stand(m, schritte):
    """Nah oder weit, unterscheidbar oder nicht: für den gezeigten Lerner und Stand."""
    kopf = f"Nach **{zahl(schritte)} Schritten**: "
    werte = f"{komma(m['bit'])} von 3 Bit unterscheidbar, Restweg zum Ziel {komma(m['rest'])} Fahrschritte"
    if m["bit"] >= UNTERSCHEIDBAR and m["rest"] <= NAH:
        return "success", kopf + f"die Fähigkeiten sind **unterscheidbar und weit** ({werte})."
    if m["bit"] >= UNTERSCHEIDBAR:
        return "warning", kopf + f"die Fähigkeiten sind **unterscheidbar, aber nah am Start** ({werte})."
    if m["weit"] >= UNTERWEGS:
        return "info", kopf + f"der Roboter **schwärmt noch aus**: Die Endfelder liegen {komma(m['weit'])} Fahrschritte vom Start, sind aber noch nicht sicher zu unterscheiden ({werte})."
    return "info", kopf + f"die Fähigkeiten sind **noch nicht unterscheidbar** ({werte})."


def verdict_vergleich(vorsichtig, optimistisch, schritte):
    """Gleicher Lohn, zwei Lerner: wer lässt weniger Restweg?"""
    a, b = vorsichtig["rest"], optimistisch["rest"]
    text = (f"Gleicher Lohn, nach {zahl(schritte)} Schritten: Restweg **{komma(a)}** beim vorsichtigen und **{komma(b)}** beim optimistischen Lerner "
            f"(ohne Fähigkeiten {komma(C.OHNE_FAEHIGKEITEN)}).")
    if b < a - 0.5:
        return "success", text + " Der optimistische kommt näher an ein beliebiges Ziel."
    if a < b - 0.5:
        return "warning", text + " Hier liegt noch der vorsichtige vorn: Der optimistische erkundet noch."
    return "info", text + " Beide liegen höchstens einen halben Fahrschritt auseinander."
