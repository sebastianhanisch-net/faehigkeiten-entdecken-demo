"""Gemeinsame Fixtures: der Gang aus fünf Feldern, an dem die Kennzahlen von Hand geprüft werden."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fae_welt import Welt  # noqa: E402

GANG = ("wwwwwww", "w     w", "wwwwwww")      # fünf Felder nebeneinander


@pytest.fixture
def gang():
    return Welt(0.0, layout=GANG)
