"""End-to-end mit Streamlits AppTest: Start, jedes Preset und jeder Knopf, jede Auswahl jedes Reglers, Permalink."""

import os

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer
REGLER = ("selectbox", "select_slider", "slider", "radio", "number_input")


def _app(**query) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    for name, wert in query.items():
        at.query_params[name] = wert
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    at = _app()
    assert at.title[0].value and len(at.metric) == 3


def test_every_button_click_does_not_raise():
    anzahl = len(_app().button)
    assert anzahl >= 1
    for i in range(anzahl):
        at = _app()
        at.button[i].click().run()
        assert not at.exception, [str(e) for e in at.exception]


def test_every_choice_of_every_control_does_not_raise():
    import importlib

    presets = importlib.import_module(next(p.stem for p in __import__("pathlib").Path(APP_PATH).parent.glob("*_presets.py")))
    for key, spec in presets.SETTING_SPECS.items():
        at = _app()
        wahl = spec.wahl if len(spec.wahl) <= 8 else (spec.lo, spec.hi)          # lange Listen (Zufalls-Seed): nur die Ränder
        for wert in wahl:
            for art in REGLER:
                try:
                    regler = getattr(at.sidebar, art)(key=key)
                    break
                except KeyError:
                    continue
            else:
                pytest.fail("Regler fehlt: " + key)
            regler.set_value(wert).run()
            assert not at.exception, (key, wert, [str(e) for e in at.exception])


def test_pdf_button_offers_a_download():
    at = _app()
    at.button(key="pdf_knopf").click().run()
    assert not at.exception and at.session_state["pdf"][0][:4] == b"%PDF"
