"""Presets: vollständig, gültig, Standard-Preset gleich Standardeinstellung, jedes liefert sein Verdikt."""

import pytest

import fae_constants as C
import fae_evaluation as ev
import fae_presets as P


def test_jedes_preset_hat_hilfe_und_nur_bekannte_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        for key, wert in preset.items():
            assert wert in P.SETTING_SPECS[P.PRESET_KEYS[key]].wahl, (name, key)


def test_erstes_preset_ist_der_standard():
    erstes = next(iter(C.PRESETS.values()))
    assert erstes == {"lerner": C.DEFAULT_LERNER, "rutschen": C.DEFAULT_RUTSCHEN, "schritte": C.DEFAULT_SCHRITTE}


@pytest.mark.parametrize("name,art,wort", [
    ("Vorsichtig", "warning", "nah am Start"),
    ("Optimistisch", "success", "unterscheidbar und weit"),
    ("Optimistisch, noch früh", "info", "schwärmt noch aus"),
    ("Mit Rutschen", "success", "unterscheidbar und weit"),
])
def test_preset_und_verdikt_passen_zusammen(name, art, wort):
    preset = C.PRESETS[name]
    m = ev.mittel(ev.lade_daten(), preset["rutschen"], preset["lerner"], preset["schritte"])
    ergebnis = ev.verdict_stand(m, preset["schritte"])
    assert ergebnis[0] == art and wort in ergebnis[1], ergebnis
