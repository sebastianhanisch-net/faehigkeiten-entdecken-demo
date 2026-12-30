"""Was die gelernten Fähigkeiten taugen, exakt aus der Politik gerechnet (keine Stichprobe), und je eine Beispielfahrt."""

import numpy as np

import fae_rng as rng
from fae_algorithm import T, softmax, waehle_befehl

EPS = 1e-12
NAMEN = ("bit", "weit", "rest")      # unterscheidbar (Bit), Endfeld vom Start (Fahrschritte), Restweg zu einem Ziel (Fahrschritte)


def endfelder(w, pi, s0, t_fahrt=T):
    """pi: (K, S, A). Verteilung des Endfelds je Fähigkeit nach t_fahrt Schritten ab s0: (K, S)."""
    d = np.zeros((len(pi), w.S))
    d[:, s0] = 1.0
    for _ in range(t_fahrt):
        neu = np.zeros_like(d)
        for a in range(w.A):
            neu += (d * pi[:, :, a]) @ w.P[a]
        d = neu
    return d


def unterscheidbarkeit(ende):
    """Wechselseitige Information zwischen Fähigkeit (gleichverteilt) und Endfeld, in Bit."""
    m = ende.mean(0)
    H = -(m * np.log2(m + EPS)).sum()
    H_bed = -(ende * np.log2(ende + EPS)).sum(1).mean()
    return float(H - H_bed)


def vom_start(ende, D, s0):
    """Erwarteter Weg vom Start zum Endfeld, gemittelt über die Fähigkeiten."""
    return float((ende @ D[s0]).mean())


def restweg(ende, D):
    """Zielfeld gleichverteilt: die dafür beste Fähigkeit wählen, erwarteter Weg von ihrem Endfeld zum Ziel."""
    return float((ende @ D).min(0).mean())


def kennzahlen(ende, D, s0):
    return (unterscheidbarkeit(ende), vom_start(ende, D, s0), restweg(ende, D))


def beispielfahrten(w, pi, s0, seed, lauf, t_fahrt=T):
    """Je Fähigkeit eine gezogene Fahrt: Feldnummern (K, t_fahrt + 1)."""
    K_ = len(pi)
    k = np.arange(K_)
    kum = np.cumsum(w.P, axis=-1)
    s = np.full(K_, s0)
    weg = [s]
    for t in range(t_fahrt):
        u = rng.uniform(seed, rng.STROM_BEISPIEL_AKTION, lauf * K_ + k, t)
        v = rng.uniform(seed, rng.STROM_BEISPIEL_RUTSCHEN, lauf * K_ + k, t)
        a = waehle_befehl(pi[k, s], u)
        s = np.minimum((kum[a, s] <= v[:, None]).sum(1), w.S - 1)
        weg.append(s)
    return np.stack(weg, axis=1)


def auswerten(w, s0, Q, alpha, D, seed, t_fahrt=T):
    """Q: (L, K, S, A). Liefert je Lauf Kennzahlen (L, 3), Endfeld-Verteilungen (L, K, S) und Beispielfahrten (L, K, t_fahrt + 1)."""
    pi = softmax(Q, alpha)
    enden = np.stack([endfelder(w, pi[l], s0, t_fahrt) for l in range(len(Q))])
    zahlen = np.array([kennzahlen(e, D, s0) for e in enden])
    fahrten = np.stack([beispielfahrten(w, pi[l], s0, seed, l, t_fahrt) for l in range(len(Q))])
    return zahlen, enden, fahrten
