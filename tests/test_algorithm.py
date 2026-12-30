"""Handrechnung: Kennzahlen am Gang aus fünf Feldern, Lohn, weicher Wert und ein Lernschritt."""

import numpy as np
import pytest

import fae_algorithm as A
import fae_kennzahlen as KZ
from fae_welt import START, TORE, Welt


def _enden(S, felder):
    e = np.zeros((len(felder), S))
    e[np.arange(len(felder)), felder] = 1.0
    return e


def test_zwei_faehigkeiten_an_den_enden_des_gangs(gang):
    D = gang.weglaengen()
    bit, weit, rest = KZ.kennzahlen(_enden(5, [0, 4]), D, 2)
    assert bit == pytest.approx(1.0, abs=1e-9)          # zwei sicher unterscheidbare Endfelder
    assert weit == 2.0                                   # beide zwei Schritte vom Start (Feldmitte)
    assert rest == pytest.approx((0 + 1 + 2 + 1 + 0) / 5)


def test_zwei_faehigkeiten_am_selben_feld_sind_nicht_unterscheidbar(gang):
    D = gang.weglaengen()
    bit, weit, rest = KZ.kennzahlen(_enden(5, [2, 2]), D, 2)
    assert bit == pytest.approx(0.0, abs=1e-9) and weit == 0.0 and rest == pytest.approx((2 + 1 + 0 + 1 + 2) / 5)


def test_lohn_ist_null_ohne_wissen_und_log_k_bei_sicherer_erkennung():
    N = np.ones((1, 8, 3))
    lauf, z, s2 = np.array([0]), np.array([2]), np.array([1])
    assert A.erkenner_lohn(N, lauf, z, s2)[0] == pytest.approx(0.0)          # q = 1/8
    N[0, 2, 1] = 1e12
    assert A.erkenner_lohn(N, lauf, z, s2)[0] == pytest.approx(np.log(8), abs=1e-9)


def test_weicher_wert_und_softmax():
    Q = np.array([[1.0, 1.0]])
    assert A.weicher_wert(Q, 0.5)[0] == pytest.approx(1.0 + 0.5 * np.log(2))
    assert list(A.softmax(Q, 0.5)[0]) == [0.5, 0.5]


def test_erster_lernschritt_von_hand(gang):
    """Ein Lauf, ein Schritt ab Feld 2: Zählung (z, s') wird 2, q = 2/9, Lohn = log(16/9); Q = 0,1 * (Lohn + 0,95 * 0,5 * log 5)."""
    Q = A.lerne(gang, 2, 0.5, 0.0, [1], seed=7, laeufe=1)[1]
    erwartet = 0.1 * (np.log(16 / 9) + 0.95 * 0.5 * np.log(5))
    assert np.count_nonzero(Q) == 1 and Q.max() == pytest.approx(erwartet)


def test_beispielfahrt_bleibt_in_nachbarfeldern():
    w = Welt(1 / 3)
    pi = np.full((8, w.S, w.A), 1 / w.A)
    wege = KZ.beispielfahrten(w, pi, w.index[START], seed=7, lauf=0)
    assert wege.shape == (8, 21) and (wege[:, 0] == w.index[START]).all()
    D = w.weglaengen()
    assert all(D[a, b] <= 1 for weg in wege for a, b in zip(weg[:-1], weg[1:]))


def test_halle_hat_104_felder_und_vier_tore():
    w = Welt()
    assert w.S == 104 and len(TORE) == 4 and np.allclose(w.P.sum(-1), 1.0)
