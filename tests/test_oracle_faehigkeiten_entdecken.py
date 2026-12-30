"""Orakel: zweite Rechenwege.

1. Der Lerner als schlichte Schleife (ein Lauf, math statt numpy) mit denselben Zufallszahlen.
2. Endfeld-Verteilungen und Kennzahlen durch Aufzählen aller Verläufe einer kurzen Fahrt.
3. Weglängen mit networkx."""

import math
from itertools import product

import numpy as np
import pytest

import fae_algorithm as A
import fae_kennzahlen as KZ
import fae_rng as rng
from fae_welt import LAYOUT, START, Welt


def _schleife(w, s0, alpha, q0, schritte, seed=7, k=8, t_fahrt=20):
    Q = [[[float(q0)] * w.A for _ in range(w.S)] for _ in range(k)]
    N = [[1.0] * w.S for _ in range(k)]
    z, s = 0, s0
    for n in range(schritte):
        if n % t_fahrt == 0:
            s, z = s0, int(rng.ganzzahl(seed, 2, 0, n // t_fahrt, k))
        hoch = max(Q[z][s])
        e = [math.exp((q - hoch) / alpha) for q in Q[z][s]]
        u, summe, a = float(rng.uniform(seed, 3, 0, n)), 0.0, 0
        for j, x in enumerate(e):
            summe += x / sum(e)
            if summe < u:
                a = j + 1
        a = min(a, w.A - 1)
        v, summe, s2 = float(rng.uniform(seed, 4, 0, n)), 0.0, 0
        for j in range(w.S):
            summe += w.P[a, s, j]
            if summe <= v:
                s2 = j + 1
        s2 = min(s2, w.S - 1)
        N[z][s2] += 1.0
        lohn = math.log(N[z][s2] / sum(N[i][s2] for i in range(k))) + math.log(k)
        m = max(Q[z][s2])
        wert = m + alpha * math.log(sum(math.exp((q - m) / alpha) for q in Q[z][s2]))
        Q[z][s][a] += 0.1 * (lohn + 0.95 * wert - Q[z][s][a])
        s = s2
    return np.array(Q)


@pytest.mark.parametrize("p,q0", [(0.0, 0.0), (1 / 3, 42.0)])
def test_lerner_stimmt_mit_der_schleife(p, q0):
    w = Welt(p)
    s0 = w.index[START]
    schnell = A.lerne(w, s0, 0.5, q0, [1500], laeufe=1)[1500][0]
    assert np.allclose(schnell, _schleife(w, s0, 0.5, q0, 1500), rtol=0, atol=1e-9)


@pytest.mark.parametrize("p", [0.0, 1 / 3])
def test_endfelder_und_kennzahlen_durch_aufzaehlen(p):
    w = Welt(p)
    s0, t = w.index[(1, 1)], 3
    r = np.random.RandomState(1).rand(2, w.S, w.A)
    pi = r / r.sum(-1, keepdims=True)
    ende = np.zeros((2, w.S))
    for k in range(2):
        for befehle in product(range(w.A), repeat=t):
            stand = {s0: 1.0}
            for a in befehle:
                neu = {}
                for s, q in stand.items():
                    for s2 in np.nonzero(w.P[a, s])[0]:
                        neu[int(s2)] = neu.get(int(s2), 0.0) + q * pi[k, s, a] * w.P[a, s, s2]
                stand = neu
            for s, q in stand.items():
                ende[k, s] += q
    assert np.allclose(ende.sum(1), 1.0)
    assert np.allclose(KZ.endfelder(w, pi, s0, t), ende)
    m = ende.mean(0)
    bit = sum(0.5 * ende[k, s] * math.log2(ende[k, s] / m[s]) for k in range(2) for s in range(w.S) if ende[k, s] > 0)
    D = w.weglaengen()
    rest = sum(min(sum(ende[k, s] * D[s, ziel] for s in range(w.S)) for k in range(2)) for ziel in range(w.S)) / w.S
    assert KZ.unterscheidbarkeit(ende) == pytest.approx(bit, abs=1e-6)
    assert KZ.restweg(ende, D) == pytest.approx(rest)
    assert KZ.vom_start(ende, D, s0) == pytest.approx(sum(0.5 * ende[k, s] * D[s0, s] for k in range(2) for s in range(w.S)))


def test_weglaengen_mit_networkx():
    nx = pytest.importorskip("networkx")
    frei = {(r, c) for r, z in enumerate(LAYOUT) for c, x in enumerate(z) if x == " "}
    g = nx.Graph([(z, (z[0] + dr, z[1] + dc)) for z in frei for dr, dc in ((1, 0), (0, 1)) if (z[0] + dr, z[1] + dc) in frei])
    w = Welt()
    D = w.weglaengen()
    for zelle, weite in nx.single_source_shortest_path_length(g, START).items():
        assert D[w.index[START], w.index[zelle]] == weite
    assert len(g) == w.S
