"""Zufall: zählerbasiertes, vektorisiertes SplitMix64.

Der i-te Wert hängt nur von (Zufalls-Seed, Strom, Lauf, Zähler) ab, nicht von der Reihenfolge oder dem Stapel der Abrufe. Verwendet werden nur ganzzahlige
Operationen (uint64, Überlauf modulo 2^64) und eine Division durch eine Zweierpotenz (exakt); keine libm-Funktion. Die Zahlen sind deshalb auf jeder Plattform gleich."""

import numpy as np

MASK = (1 << 64) - 1
_G = np.uint64(0x9E3779B97F4A7C15)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11, _S32 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11), np.uint64(32)

# Ströme (jeder Zweck eigener Strom)
STROM_FAEHIGKEIT = 2    # welche Fähigkeit eine Fahrt übt
STROM_AKTION = 3        # Wahl des Befehls
STROM_RUTSCHEN = 4      # wohin der Befehl führt
STROM_BEISPIEL_AKTION = 9      # gespeicherte Beispielfahrten
STROM_BEISPIEL_RUTSCHEN = 10


def splitmix_u64(seed: int, idx) -> np.ndarray:
    """Wert Nummer idx (ab 0) der SplitMix64-Folge mit Startwert `seed`; idx ganzzahliges Array oder Skalar."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed & MASK) + (np.asarray(idx, dtype=np.uint64) + np.uint64(1)) * _G
        z = (z ^ (z >> _S30)) * _C1
        z = (z ^ (z >> _S27)) * _C2
        return z ^ (z >> _S31)


def index(strom: int, lauf, zaehler) -> np.ndarray:
    """Zusammengesetzter Zähler: Strom (unter 2^16), Lauf (unter 2^16), Zähler (unter 2^32); vektorisiert."""
    return ((np.uint64(strom) << np.uint64(48)) | (np.asarray(lauf, dtype=np.uint64) << _S32)
            | np.asarray(zaehler, dtype=np.uint64))


def roh(seed: int, strom: int, lauf, zaehler) -> np.ndarray:
    return splitmix_u64(seed, index(strom, lauf, zaehler))


def uniform(seed: int, strom: int, lauf, zaehler) -> np.ndarray:
    """Gleichverteilt in [0, 1) mit 53 Bit (exakt: ganze Zahl mal 2^-53)."""
    z = roh(seed, strom, lauf, zaehler)
    return (z >> _S11).astype(np.float64) * (1.0 / float(1 << 53))


def ganzzahl(seed: int, strom: int, lauf, zaehler, n: int) -> np.ndarray:
    """Ganzzahl in 0..n-1 (n < 2^31): obere 32 Bit mal n, geteilt durch 2^32 (rein ganzzahlig, kein Rest der Division)."""
    z = roh(seed, strom, lauf, zaehler)
    return (((z >> _S32) * np.uint64(n)) >> _S32).astype(np.int64)
