"""Erzeugt fae_daten.npz. Aufruf im Ordner der Demo: python tools/fae_erzeugen.py (rund eine halbe Stunde bei 8 Prozessen).

Je Kombination aus Rutschen, Lerner und Zufalls-Seed: 10 Läufe, Kennzahlen an jeder Marke. Endfeld-Verteilungen und Beispielfahrten nur für den ersten Seed."""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

import fae_algorithm as A  # noqa: E402
import fae_constants as C  # noqa: E402
import fae_kennzahlen as KZ  # noqa: E402
from fae_welt import START, Welt  # noqa: E402

ZIEL_DATEI = Path(__file__).resolve().parent.parent / "fae_daten.npz"


def ein_auftrag(auftrag):
    rutschen, lerner, seed = auftrag
    w = Welt(C.RUTSCHEN[rutschen])
    D = w.weglaengen()
    s0 = w.index[START]
    zahlen, enden, fahrten = [], [], []
    t = time.time()

    def melde(n, Q):
        z, e, f = KZ.auswerten(w, s0, Q, C.ALPHA, D, seed)
        zahlen.append(z)
        enden.append(e)
        fahrten.append(f)
        print(f"{rutschen} {lerner} Seed {seed} n={n}: bit {z[:, 0].mean():.2f} | weit {z[:, 1].mean():.2f} | Restweg {z[:, 2].mean():.2f} ({time.time() - t:.0f} s)", flush=True)

    A.lerne(w, s0, C.ALPHA, C.STARTWERT[lerner], list(C.MARKEN), seed=seed, laeufe=C.LAEUFE, melde=melde)
    return auftrag, np.array(zahlen), np.array(enden, dtype=np.float32), np.array(fahrten, dtype=np.uint8)


def schluessel(rutschen, lerner, seed):
    return f"{rutschen}_{lerner}_{seed}"


def main():
    auftraege = [(r, l, s) for s in (C.SEED, C.SEED_GEGEN) for r in C.RUTSCHEN for l in C.STARTWERT]
    daten = {}
    with ProcessPoolExecutor(max_workers=len(auftraege)) as pool:
        for (r, l, s), zahlen, enden, fahrten in pool.map(ein_auftrag, auftraege):
            daten["zahlen_" + schluessel(r, l, s)] = zahlen
            if s == C.SEED:
                daten["enden_" + schluessel(r, l, s)] = enden
                daten["fahrten_" + schluessel(r, l, s)] = fahrten
    np.savez_compressed(ZIEL_DATEI, marken=np.array(C.MARKEN), **daten)
    print("gespeichert:", ZIEL_DATEI, ZIEL_DATEI.stat().st_size, "Byte")


if __name__ == "__main__":
    main()
