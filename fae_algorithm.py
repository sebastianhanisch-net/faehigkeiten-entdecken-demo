"""Fähigkeiten ohne Belohnung lernen: tabellarisches weiches Q-Lernen mit gezähltem Erkenner; L Läufe nebeneinander.

Je Fahrt wird eine Fähigkeit z gleichverteilt gezogen; T Schritte ab Start. Lohn je Schritt: log q(z | neues Feld) - log(1/K), wobei q aus den bisherigen
Zählungen kommt (je Feld und Fähigkeit 1 vorab). Befehle werden mit softmax(Q / alpha) gewählt; Lernziel r + gamma * alpha * logsumexp(Q(s') / alpha).
Der Lohn ist derselbe wie bei DIAYN (Eysenbach u. a.), das Lernverfahren ist hier eine Tabelle."""

import numpy as np

import fae_rng as rng

K, T = 8, 20              # Fähigkeiten, Schritte je Fahrt
LR, GAMMA = 0.1, 0.95


def softmax(Q, alpha):
    """Befehlswahrscheinlichkeiten je Zeile (letzte Achse)."""
    m = Q.max(-1, keepdims=True)
    e = np.exp((Q - m) / alpha)
    return e / e.sum(-1, keepdims=True)


def waehle_befehl(pi, u):
    """Befehlsnummer je Lauf aus den Wahrscheinlichkeiten `pi` (L, A) und gleichverteilten Zahlen `u`."""
    return np.minimum((np.cumsum(pi, -1) < u[:, None]).sum(1), pi.shape[-1] - 1)


def naechstes_feld(kum, a, s, v):
    """Folgefeld je Lauf; `kum` = kumulierte Übergänge (A, S, S)."""
    return np.minimum((kum[a, s] <= v[:, None]).sum(1), kum.shape[-1] - 1)


def erkenner_lohn(N, lauf, z, s2, k=K):
    """log q(z | Feld) - log(1/K) aus den Zählungen N (L, K, S)."""
    return np.log(N[lauf, z, s2] / N[lauf, :, s2].sum(1)) + np.log(k)


def weicher_wert(Q2, alpha):
    """alpha * logsumexp(Q2 / alpha) je Zeile."""
    m = Q2.max(1)
    return m + alpha * np.log(np.exp((Q2 - m[:, None]) / alpha).sum(1))


def lerne(w, s0, alpha, q0, marken, seed=7, laeufe=10, k=K, t_fahrt=T, melde=None):
    """Lernt bis zur letzten Marke; ruft an jeder Marke `melde(schritte, Q)` und gibt {Marke: Q (Kopie)} zurück."""
    Q = np.full((laeufe, k, w.S, w.A), float(q0))
    N = np.ones((laeufe, k, w.S))
    i = np.arange(laeufe)
    kum = np.cumsum(w.P, axis=-1)
    s = np.full(laeufe, s0)
    z = np.zeros(laeufe, dtype=int)
    aus = {}
    for n in range(marken[-1]):
        if n % t_fahrt == 0:
            s = np.full(laeufe, s0)
            z = rng.ganzzahl(seed, rng.STROM_FAEHIGKEIT, i, n // t_fahrt, k)
        a = waehle_befehl(softmax(Q[i, z, s], alpha), rng.uniform(seed, rng.STROM_AKTION, i, n))
        s2 = naechstes_feld(kum, a, s, rng.uniform(seed, rng.STROM_RUTSCHEN, i, n))
        N[i, z, s2] += 1.0
        ziel = erkenner_lohn(N, i, z, s2, k) + GAMMA * weicher_wert(Q[i, z, s2], alpha)
        Q[i, z, s, a] += LR * (ziel - Q[i, z, s, a])
        s = s2
        if n + 1 in marken:
            aus[n + 1] = Q.copy()
            if melde:
                melde(n + 1, aus[n + 1])
    return aus
