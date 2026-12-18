"""The route map: every airport as a dot (together they trace the US), with a draggable route."""
from pathlib import Path

import numpy as np
import streamlit as st

WIDTH = 720
PAD = 34
MAX_MAJORS = 30
MIN_SPACING = 18  # map units between major airports, so each can be picked with a finger or mouse

CSS = """
.map { font-family: var(--st-font); }
svg { display: block; width: 100%; max-height: 440px; overflow: visible; user-select: none; -webkit-user-select: none; }
.dot { fill: #35566C; }
.major { fill: #8DB3CA; }
.major.target { fill: #F5BD4F; }
.arc { fill: none; stroke: #6CCBFF; stroke-width: 2.5; stroke-linecap: round; pointer-events: none; }
.end { cursor: grab; }
.end circle { touch-action: none; }
.dragging, .dragging .end { cursor: grabbing; }
.hit { fill: transparent; }
.end:hover .hit, .dragging .hit { fill: rgba(108, 203, 255, 0.12); }
.knob { fill: #6CCBFF; stroke: #091722; stroke-width: 2; }
.label { fill: #E8F1F6; font-weight: 700; stroke: #091722; stroke-width: 5; paint-order: stroke; pointer-events: none; }
.status { color: #9DB4C2; font-size: 0.9rem; line-height: 1.5; min-height: 1.5em; margin-top: 0.4rem; }
"""

_component = st.components.v2.component(
    "route_map", html='<div class="map"></div>', css=CSS,
    js=(Path(__file__).parent / "route_map.js").read_text())


def project(lat, lon):
    """Albers equal-area conic, the usual projection for US maps. Returns x, y (y points down)."""
    lat, lon = np.radians(np.asarray(lat, float)), np.asarray(lon, float)
    lon = np.where(lon > 0, lon - 360, lon)  # keep Guam and Saipan to the west of Hawaii
    p1, p2, p0 = np.radians([29.5, 45.5, 38])
    n = (np.sin(p1) + np.sin(p2)) / 2
    c = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho = np.sqrt(c - 2 * n * np.sin(lat)) / n
    rho0 = np.sqrt(c - 2 * n * np.sin(p0)) / n
    theta = n * np.radians(lon + 96)
    return rho * np.sin(theta), rho * np.cos(theta) - rho0


def map_data(predictor, origin, dest):
    """Everything route_map.js needs to draw the map and show delay rates during a drag."""
    coords = predictor.coords
    x, y = project(coords["LATITUDE"], coords["LONGITUDE"])
    # Frame the lower 48, stretched to reach the route if it goes further
    lower_48 = (coords["LATITUDE"].between(24, 50) & coords["LONGITUDE"].between(-126, -66)).to_numpy()
    in_view = lower_48 | coords.index.isin([origin, dest])
    x0, x1, y0, y1 = x[in_view].min(), x[in_view].max(), y[in_view].min(), y[in_view].max()
    scale = (WIDTH - 2 * PAD) / (x1 - x0)
    height = (y1 - y0) * scale + 2 * PAD
    px, py = ((x - x0) * scale + PAD).round(1), ((y - y0) * scale + PAD).round(1)
    at = {code: (float(a), float(b)) for code, a, b in zip(coords.index, px, py)
          if 0 <= a <= WIDTH and 0 <= b <= height}

    # The busiest airports, skipping any too close to a busier one (JFK and EWR sit on top of LGA)
    majors = []
    for code in predictor.busiest_airports:
        if code in at and all(np.hypot(at[code][0] - at[m][0], at[code][1] - at[m][1]) >= MIN_SPACING
                              for m in majors):
            majors.append(code)
            if len(majors) == MAX_MAJORS:
                break

    codes = list(dict.fromkeys([*majors, origin, dest]))
    routes = predictor.routes
    routes = routes[routes.index.get_level_values(0).isin(codes) & routes.index.get_level_values(1).isin(codes)]
    return {
        "width": WIDTH, "height": round(float(height)), "origin": origin, "dest": dest, "majors": majors,
        "dots": [xy for code, xy in at.items() if code not in codes],
        "airports": {c: {"x": at[c][0], "y": at[c][1], "city": coords.at[c, "CITY"]} for c in codes},
        "rates": {f"{o}-{d}": [round(float(rate), 4), int(n)] for (o, d), rate, n
                  in zip(routes.index, routes["DELAY_RATE"], routes["FLIGHTS"])},
    }


def route_map(predictor, origin, dest, key, on_route_change):
    """Draws the map. After a drag, on_route_change runs with session_state[key].route set."""
    return _component(data=map_data(predictor, origin, dest), key=key, on_route_change=on_route_change)
