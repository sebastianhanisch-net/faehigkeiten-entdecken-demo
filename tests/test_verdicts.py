"""Verdikte an von Hand gesetzten Werten: jede Schwelle und jede Zahl im Text."""

import pytest

import fae_evaluation as ev


def _m(bit, weit, rest):
    return {"bit": bit, "weit": weit, "rest": rest}


def test_unterscheidbar_und_weit():
    art, text = ev.verdict_stand(_m(3.0, 8.9, 2.73), 500000)
    assert art == "success" and "500 000 Schritten" in text and "3,0 von 3 Bit" in text and "Restweg zum Ziel 2,7" in text


def test_unterscheidbar_aber_nah():
    art, text = ev.verdict_stand(_m(2.9, 1.7, 6.3), 500000)
    assert art == "warning" and "**unterscheidbar, aber nah am Start**" in text


def test_schwaermt_noch_aus_und_noch_nicht_unterscheidbar():
    art, text = ev.verdict_stand(_m(0.7, 6.2, 5.8), 100000)
    assert art == "info" and "schwärmt noch aus" in text and "6,2 Fahrschritte vom Start" in text
    art, text = ev.verdict_stand(_m(1.2, 2.0, 7.3), 1000)
    assert art == "info" and "noch nicht unterscheidbar" in text


@pytest.mark.parametrize("bit,rest,art", [(ev.UNTERSCHEIDBAR, ev.NAH, "success"), (ev.UNTERSCHEIDBAR, ev.NAH + 0.01, "warning"), (ev.UNTERSCHEIDBAR - 0.01, ev.NAH, "info")])
def test_schwellen_sind_inklusive(bit, rest, art):
    assert ev.verdict_stand(_m(bit, 5.0, rest), 1000)[0] == art


def test_vergleich_nennt_beide_restwege():
    art, text = ev.verdict_vergleich(_m(2.9, 1.7, 6.32), _m(3.0, 8.9, 2.73), 500000)
    assert art == "success" and "**6,3**" in text and "**2,7**" in text and "7,6" in text
    assert ev.verdict_vergleich(_m(2.9, 1.7, 6.3), _m(0.1, 3.0, 7.9), 20000)[0] == "warning"
    assert ev.verdict_vergleich(_m(2.0, 1.7, 6.3), _m(2.0, 3.0, 6.5), 20000)[0] == "info"
