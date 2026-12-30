"""Abbildungen: Halle mit den Beispielfahrten, Endfelder je Fähigkeit, Verlauf über die Trainingsschritte (alle Achsen fest)."""

import plotly.graph_objects as go

import fae_constants as C
from fae_welt import LAYOUT, START, TORE

_ACHSE = dict(fixedrange=True, showgrid=False, zeroline=False, showticklabels=False)


def _halle(fig):
    formen = []
    for r, zeile in enumerate(LAYOUT):
        for c, x in enumerate(zeile):
            farbe = "rgba(90,90,90,0.75)" if x == "w" else "rgba(214,160,40,0.35)" if (r, c) in TORE else "rgba(150,150,150,0.10)"
            formen.append(dict(type="rect", x0=c - 0.5, x1=c + 0.5, y0=r - 0.5, y1=r + 0.5, fillcolor=farbe, line=dict(width=0.5, color="rgba(128,128,128,0.35)"), layer="below"))
    fig.update_layout(shapes=formen)


def _rahmen(fig, hoehe):
    zeilen, spalten = len(LAYOUT), len(LAYOUT[0])
    fig.add_trace(go.Scatter(x=[-0.6, spalten - 0.4], y=[-0.6, zeilen - 0.4], mode="markers", marker=dict(size=1, opacity=0), hoverinfo="skip", showlegend=False))
    fig.add_annotation(x=START[1], y=START[0], text="<b>S</b>", showarrow=False, font=dict(size=14, color="#1f2937"), bgcolor="rgba(255,255,255,0.95)")
    fig.update_layout(height=hoehe, margin=dict(l=4, r=4, t=4, b=4), plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
                      xaxis=dict(**_ACHSE), yaxis=dict(autorange="reversed", scaleanchor="x", **_ACHSE))
    return fig


def figur_fahrten(zellen, fahrten, hoehe=440):
    """Eine Fahrt je Fähigkeit; die Linien sind leicht versetzt, damit gleiche Wege sichtbar bleiben. Punkt = Endfeld der Fahrt."""
    fig = go.Figure()
    _halle(fig)
    for k, weg in enumerate(fahrten):
        v = (k - 3.5) * 0.07
        xs = [zellen[int(s)][1] + v for s in weg]
        ys = [zellen[int(s)][0] + v for s in weg]
        farbe = C.FAEHIGKEIT_FARBEN[k]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=farbe, width=2.5), opacity=0.85, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[xs[-1]], y=[ys[-1]], mode="markers", marker=dict(size=13, color=farbe, line=dict(width=1.5, color="white")),
                                 hovertemplate=f"Fähigkeit {k + 1}<extra></extra>"))
    return _rahmen(fig, hoehe)


def figur_enden(zellen, enden, hoehe=440):
    """Je Feld die Fähigkeit, die dort am häufigsten endet; je kräftiger, desto wahrscheinlicher endet sie dort."""
    fig = go.Figure()
    _halle(fig)
    bester = enden.argmax(0)
    wert = enden.max(0)
    hoechst = max(float(wert.max()), 1e-9)
    xs, ys, farben, daten, deckung = [], [], [], [], []
    for s, (r, c) in enumerate(zellen):
        if wert[s] < 0.005:
            continue
        xs.append(c)
        ys.append(r)
        farben.append(C.FAEHIGKEIT_FARBEN[int(bester[s])])
        deckung.append(0.15 + 0.85 * float(wert[s]) / hoechst)
        daten.append((int(bester[s]) + 1, 100 * float(wert[s])))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(symbol="square", size=21, color=farben, opacity=deckung), customdata=daten,
                             hovertemplate="Fähigkeit %{customdata[0]} endet hier in %{customdata[1]:.0f} % ihrer Fahrten<extra></extra>"))
    return _rahmen(fig, hoehe)


def figur_verlauf(kurven, groesse, titel, schritte, bezug=None, hoehe=330):
    """`kurven`: {Lerner: {Schritte: Mittel}}; `groesse` in {"rest", "bit"}."""
    fig = go.Figure()
    for lerner, punkte in kurven.items():
        xs = sorted(punkte)
        fig.add_trace(go.Scatter(x=xs, y=[punkte[x][groesse] for x in xs], mode="lines+markers", name=C.LERNER_NAMEN[lerner],
                                 line=dict(color=C.FARBEN[lerner], width=2.5), marker=dict(size=6), hovertemplate="%{x} Schritte: %{y:.2f}<extra></extra>"))
    if bezug is not None:
        fig.add_hline(y=bezug, line=dict(color="rgba(128,128,128,0.9)", width=1.5, dash="dot"), annotation_text="ohne Fähigkeiten", annotation_position="top right")
    fig.add_vline(x=schritte, line=dict(color="rgba(128,128,128,0.8)", width=1.5, dash="dash"))
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      xaxis=dict(type="log", title="Trainingsschritte", fixedrange=True, tickvals=[1000, 10000, 100000, 1000000], ticktext=["1 000", "10 000", "100 000", "1 Mio."]),
                      yaxis=dict(title=titel, rangemode="tozero", fixedrange=True))
    return fig
