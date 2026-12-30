"""Regler-Werte, Namen, Farben und Presets."""

LERNER_NAMEN = {"vorsichtig": "Vorsichtig (Startwerte 0)", "optimistisch": "Optimistisch (Startwerte 42)"}
STARTWERT = {"vorsichtig": 0.0, "optimistisch": 42.0}      # 42: etwas über 20 * ln 8 = 41,6, dem höchsten unverzinsten Lohn einer Fahrt
RUTSCHEN = {"nie": 0.0, "oft": 1.0 / 3.0}
RUTSCHEN_NAMEN = {"nie": "Nie (p = 0)", "oft": "Jeder dritte Fahrbefehl (p = 1/3)"}
MARKEN = (1000, 5000, 20000, 50000, 100000, 200000, 500000, 1000000, 2000000, 3000000)
ALPHA = 0.5               # Gewicht der Befehls-Entropie (wie in der Messung, dort auch 0,1 geprüft)
LAEUFE = 10
SEED, SEED_GEGEN = 7, 11  # der erste wird gezeigt, der zweite ist die Gegenprobe
OHNE_FAEHIGKEITEN = 7.63  # Fahrschritte vom Start zu einem Zielfeld im Mittel (Test rechnet nach)

DEFAULT_LERNER, DEFAULT_RUTSCHEN, DEFAULT_SCHRITTE, DEFAULT_LAUF = "vorsichtig", "nie", 500000, 1

FARBEN = {"vorsichtig": "#b4541d", "optimistisch": "#2F6B65"}
FAEHIGKEIT_FARBEN = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf")

PRESETS = {
    "Vorsichtig": {"lerner": "vorsichtig", "rutschen": "nie", "schritte": 500000},
    "Optimistisch": {"lerner": "optimistisch", "rutschen": "nie", "schritte": 500000},
    "Optimistisch, noch früh": {"lerner": "optimistisch", "rutschen": "nie", "schritte": 100000},
    "Mit Rutschen": {"lerner": "optimistisch", "rutschen": "oft", "schritte": 3000000},
}
PRESET_HELP = {
    "Vorsichtig": "Alle Startwerte 0, kein Rutschen, 500 000 Schritte: unterscheidbar, aber nah am Start.",
    "Optimistisch": "Derselbe Lohn, Startwerte 42, 500 000 Schritte: unterscheidbar und weit.",
    "Optimistisch, noch früh": "Nach 100 000 Schritten erkundet er noch: weit, aber kaum unterscheidbar.",
    "Mit Rutschen": "Jeder dritte Fahrbefehl rutscht: Weit enden die Fähigkeiten schon früher, weitgehend unterscheidbar sind sie erst bei 3 Millionen Schritten.",
}
