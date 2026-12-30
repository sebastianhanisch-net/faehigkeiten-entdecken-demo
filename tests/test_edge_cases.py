"""Randfälle: ein einziges Feld, erste Marke, jede gespeicherte Kombination."""

import numpy as np
import pytest

import fae_algorithm as A
import fae_constants as C
import fae_evaluation as ev
import fae_kennzahlen as KZ
from fae_welt import Welt


def test_ein_einzelnes_feld():
    w = Welt(0.0, layout=("www", "w w", "www"))
    Q = A.lerne(w, 0, 0.5, 0.0, [40], laeufe=2)[40]
    zahlen, enden, wege = KZ.auswerten(w, 0, Q, 0.5, w.weglaengen(), seed=7)
    assert np.allclose(zahlen, 0.0, atol=1e-9) and np.allclose(enden, 1.0) and not wege.any()


@pytest.mark.parametrize("rutschen", list(C.RUTSCHEN))
@pytest.mark.parametrize("lerner", list(C.STARTWERT))
def test_gespeicherte_werte_liegen_im_moeglichen_bereich(rutschen, lerner):
    daten = ev.lade_daten()
    assert ev.marken(daten) == list(C.MARKEN)
    for seed in (C.SEED, C.SEED_GEGEN):
        z = daten[f"zahlen_{rutschen}_{lerner}_{seed}"]
        assert z.shape == (len(C.MARKEN), C.LAEUFE, 3)
        assert (z[..., 0] >= -1e-9).all() and (z[..., 0] <= 3 + 1e-9).all() and (z[..., 1] >= 0).all() and (z[..., 2] >= 0).all()
    for t in C.MARKEN:
        enden = ev.enden(daten, rutschen, lerner, t, C.LAEUFE)
        assert enden.shape == (8, 104) and np.allclose(enden.sum(1), 1.0, atol=1e-5)
        assert ev.fahrten(daten, rutschen, lerner, t, 1).shape == (8, 21)
