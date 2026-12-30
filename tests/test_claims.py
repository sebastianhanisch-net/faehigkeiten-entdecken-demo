"""Jede Zahl der README, nachgeprüft an fae_daten.npz; kurze Stücke werden neu gerechnet."""

import numpy as np
import pytest

import fae_algorithm as A
import fae_constants as C
import fae_evaluation as ev
import fae_kennzahlen as KZ
from fae_welt import START, Welt

DATEN = ev.lade_daten()


@pytest.mark.parametrize("r,lerner,schritte,erwartet", [
    ("nie", "vorsichtig", 500000, (2.87, 1.61, 6.38)),
    ("nie", "optimistisch", 500000, (3.00, 8.94, 2.73)),
    ("oft", "vorsichtig", 500000, (2.76, 1.56, 6.71)),
    ("oft", "optimistisch", 500000, (0.19, 6.25, 6.49)),
    ("oft", "vorsichtig", 3000000, (2.76, 1.55, 6.71)),
    ("oft", "optimistisch", 3000000, (2.57, 5.25, 3.44)),
])
def test_haupttabelle(r, lerner, schritte, erwartet):
    m = ev.mittel(DATEN, r, lerner, schritte)
    assert (m["bit"], m["weit"], m["rest"]) == pytest.approx(erwartet, abs=0.0051)


VERLAUF = {   # Restweg bei 20 000, 100 000, 200 000, 500 000, 1 Mio., 3 Mio.
    ("nie", "vorsichtig"): (6.38, 6.38, 6.38, 6.38, 6.38, 6.38),
    ("nie", "optimistisch"): (7.91, 6.64, 4.86, 2.73, 2.72, 2.72),
    ("oft", "vorsichtig"): (6.77, 6.72, 6.72, 6.71, 6.71, 6.71),
    ("oft", "optimistisch"): (8.22, 7.95, 7.58, 6.49, 5.16, 3.44),
}


@pytest.mark.parametrize("schluessel", list(VERLAUF))
def test_verlaufstabelle(schluessel):
    werte = [ev.mittel(DATEN, *schluessel, t)["rest"] for t in (20000, 100000, 200000, 500000, 1000000, 3000000)]
    assert werte == pytest.approx(VERLAUF[schluessel], abs=0.0051)


@pytest.mark.parametrize("seed", [C.SEED, C.SEED_GEGEN])
def test_vorsichtiger_ist_nach_20_000_schritten_fertig(seed):
    for r in C.RUTSCHEN:
        k = ev.kurve(DATEN, r, "vorsichtig", seed)
        assert all(abs(k[t]["rest"] - k[C.MARKEN[-1]]["rest"]) < 0.1 for t in C.MARKEN if t >= 20000)


def test_ab_wann_der_optimistische_vorn_liegt():
    def vor(r, t):
        return ev.mittel(DATEN, r, "vorsichtig", t)["rest"] - ev.mittel(DATEN, r, "optimistisch", t)["rest"]

    assert vor("nie", 100000) < 0 and all(vor("nie", t) > 0.5 for t in C.MARKEN if t >= 200000)
    assert vor("oft", 200000) < 0 and 0 < vor("oft", 500000) < 0.5 and all(vor("oft", t) > 0.5 for t in C.MARKEN if t >= 1000000)


def test_vorsprung_bei_500_000_mit_rutschen_ist_knapp():
    for seed, erwartet in ((C.SEED, 0.23), (C.SEED_GEGEN, 0.35)):
        a, b = (ev.je_lauf(DATEN, "oft", name, 500000, seed)[:, 2] for name in ("vorsichtig", "optimistisch"))
        assert a.mean() - b.mean() == pytest.approx(erwartet, abs=0.0051)
        assert b.max() > a.min()                                            # die Läufe überlappen


def test_unterscheidbar_mit_genug_training():
    werte = [ev.mittel(DATEN, r, name, C.MARKEN[-1], seed)["bit"] for r in C.RUTSCHEN for name in C.STARTWERT for seed in (C.SEED, C.SEED_GEGEN)]
    assert round(min(werte), 1) == 2.6 and max(werte) <= 3 + 1e-9


def test_zweiter_seed():
    werte = {(r, l, t): ev.mittel(DATEN, r, l, t, C.SEED_GEGEN)["rest"] for r, t in (("nie", 500000), ("oft", 3000000)) for l in C.STARTWERT}
    assert werte[("nie", "vorsichtig", 500000)] == pytest.approx(6.32, abs=0.0051)
    assert werte[("nie", "optimistisch", 500000)] == pytest.approx(2.90, abs=0.0051)
    assert werte[("oft", "vorsichtig", 3000000)] == pytest.approx(6.75, abs=0.0051)
    assert werte[("oft", "optimistisch", 3000000)] == pytest.approx(3.30, abs=0.0051)


def test_bezugswerte_ohne_faehigkeiten_und_beste_felder():
    w = Welt()
    D, s0 = w.weglaengen(), w.index[START]
    assert D[s0].mean() == pytest.approx(C.OHNE_FAEHIGKEITEN, abs=0.0051)
    erlaubt = np.flatnonzero(D[s0] <= A.T)                  # was in einer Fahrt erreichbar ist
    wahl = []
    for _ in range(A.K):
        wahl.append(min(erlaubt, key=lambda c: D[wahl + [c]].min(0).mean()))
    for _ in range(5):
        for j in range(A.K):
            wahl[j] = min(erlaubt, key=lambda c: D[wahl[:j] + wahl[j + 1:] + [c]].min(0).mean())
    assert D[wahl].min(0).mean() == pytest.approx(1.77, abs=0.0051)    # gierig und durch Tauschen verbessert, keine bewiesene Bestwahl


@pytest.mark.parametrize("r", list(C.RUTSCHEN))
@pytest.mark.parametrize("lerner", list(C.STARTWERT))
def test_die_ersten_1000_schritte_neu_gerechnet(r, lerner):
    """Band statt Gleichheit: exp und log weichen zwischen Plattformen in der letzten Stelle ab."""
    w = Welt(C.RUTSCHEN[r])
    s0 = w.index[START]
    Q = A.lerne(w, s0, C.ALPHA, C.STARTWERT[lerner], [1000], seed=C.SEED, laeufe=C.LAEUFE)[1000]
    zahlen, _, _ = KZ.auswerten(w, s0, Q, C.ALPHA, w.weglaengen(), C.SEED)
    assert zahlen.mean(0) == pytest.approx(ev.je_lauf(DATEN, r, lerner, 1000).mean(0), abs=0.05)
