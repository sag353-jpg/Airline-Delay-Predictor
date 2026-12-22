"""Flight delay predictor. Run with:  streamlit run app.py"""
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st

from predict import Predictor
from route_map import route_map

st.set_page_config(page_title="Will you land on time?", page_icon=":material/flight_land:", layout="wide")

AIRLINE_NAMES = {
    "9E": "Endeavor Air (Delta Connection)", "AA": "American Airlines", "AS": "Alaska Airlines",
    "B6": "JetBlue", "DL": "Delta Air Lines", "F9": "Frontier", "G4": "Allegiant Air",
    "HA": "Hawaiian Airlines", "MQ": "Envoy Air (American Eagle)", "NK": "Spirit Airlines",
    "OH": "PSA Airlines (American Eagle)", "OO": "SkyWest", "UA": "United Airlines",
    "WN": "Southwest Airlines", "YX": "Republic Airways",
}
FORECAST_DAYS = 16  # Open-Meteo forecast horizon


@st.cache_resource
def get_predictor():
    return Predictor("advance")


@st.cache_data(ttl=3600, show_spinner=False)
def get_forecast(airports):
    # Cached for an hour per airport pair, so repeat lookups don't re-download
    return get_predictor().forecast_weather(list(airports))


def local_today():
    """Today's date where the visitor is (a hosted server's clock is usually UTC)."""
    return datetime.now(ZoneInfo(st.context.timezone or "America/New_York")).date()


def hhmm(t):
    return t.hour * 100 + t.minute


def to_time(hhmm_value):
    hhmm_value = int(hhmm_value) % 2400
    return time(hhmm_value // 100, hhmm_value % 100)


predictor = get_predictor()
today = local_today()

# ---------- Look ----------
ACCENT, MUTED, BAR = "#6CCBFF", "#9DB4C2", "#416A84"
LOW, MODERATE, HIGH = "#5AD19A", "#F5BD4F", "#FF8474"

st.html("""<style>
.stMainBlockContainer { max-width: 1240px; padding-top: 3.5rem; padding-bottom: 3rem; }
.hero { font-size: clamp(2.3rem, 5.2vw, 4rem); font-weight: 700; line-height: 1.05;
        letter-spacing: -0.035em; padding-bottom: 1.1rem; }
.hero span { color: #6CCBFF; white-space: nowrap; }
.lede { color: #9DB4C2; max-width: 62ch; margin: .9rem 0 1.4rem; line-height: 1.55; }
.risk { display: flex; flex-wrap: wrap; align-items: center; gap: .4rem 1.5rem; }
.risk .number { font-size: 5rem; font-weight: 700; line-height: 1; letter-spacing: -0.04em; }
.risk .verdict { font-size: 1.35rem; font-weight: 700; }
.risk .note, .muted { color: #9DB4C2; font-size: .9rem; line-height: 1.5; }
.heading { font-weight: 700; font-size: 1.05rem; margin-bottom: .5rem; }
.factor { display: flex; justify-content: space-between; gap: 1rem; padding: .5rem 0;
          border-bottom: 1px solid #1D3648; }
.factor:last-child { border-bottom: 0; }
.factor b { white-space: nowrap; }
.facts { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }
.facts strong { display: block; font-size: 1.45rem; }
.stButton button[kind="primary"], .stButton button[kind="primary"] p { color: #091722; font-weight: 700; }
</style>""")


def html(content):
    st.markdown(content, unsafe_allow_html=True)


def airport_label(code):
    return f"{predictor.coords.at[code, 'CITY']} ({code})"


def risk_level(p):
    if p < 0.15:
        return "Low risk of delay", LOW
    if p < 0.30:
        return "Moderate risk of delay", MODERATE
    return "High risk of delay", HIGH


def hour_label(hour):
    return f"{hour % 12 or 12} {'AM' if hour < 12 else 'PM'}"


def weather_text(inputs, side):
    """One line describing the forecast at the origin or destination."""
    temp, gust = inputs[f"{side}_TEMP"], inputs[f"{side}_GUST"]
    if pd.isna(temp):
        return "No forecast available"
    if inputs[f"{side}_SNOW"] > 0:
        sky = "Snow"
    elif inputs[f"{side}_PRCP"] > 0:
        sky = "Rain"
    elif inputs[f"{side}_WCODE"] in (45, 48):
        sky = "Fog"
    elif inputs[f"{side}_CLDC"] >= 60:
        sky = "Cloudy"
    else:
        sky = "Mostly clear"
    text = f"{sky}, {temp * 9 / 5 + 32:.0f}°F"
    return text if pd.isna(gust) else f"{text}, gusts {gust * 0.6214:.0f} mph"


# ---------- Form state ----------
# The dropdowns, flight lookup and map all change the same trip, so it lives in session_state
for field, value in {"origin": "ATL", "dest": "LGA", "dep": time(17, 30), "arr": time(19, 40),
                     "flight_date": today + timedelta(days=1)}.items():
    st.session_state.setdefault(field, value)


def look_up_flight():
    state = st.session_state
    number, carrier = state.flight_number.strip(), state.airline
    if not (number.isascii() and number.isdigit()):
        return
    legs = predictor.lookup_flight(carrier, number)
    state.pop("legs", None)
    state.pop("leg_choice", None)
    if legs.empty:
        state.lookup_message = f"No recent {carrier} {number} flights found. Enter the details below."
    else:
        state.legs = legs
        use_leg()


def use_leg():
    state = st.session_state
    leg = state.legs.iloc[state.get("leg_choice", 0)]
    state.origin, state.dest = leg.ORIGIN_AIRPORT, leg.DESTINATION_AIRPORT
    state.dep, state.arr = to_time(leg.SCHEDULED_DEPARTURE), to_time(leg.SCHEDULED_ARRIVAL)


def route_changed():
    """A new route needs a new arrival time: use a typical flight's length."""
    state = st.session_state
    state.pop("legs", None)  # the looked-up flight no longer applies
    if state.origin != state.dest:
        state.arr = to_time(predictor.typical_arrival(state.origin, state.dest, state.flight_date, hhmm(state.dep)))


def route_dragged():
    state = st.session_state
    route = state.route_map.route
    if not route or route["origin"] == route["dest"] or not {route["origin"], route["dest"]} <= set(predictor.airports):
        return
    state.origin, state.dest = route["origin"], route["dest"]
    route_changed()
    # If a prediction is on screen, replace it with one for the new route
    state.predict_again = state.get("showing_result", False)


html('<div class="hero" role="heading" aria-level="1">Will you land <span>on time?</span></div>'
     '<p class="lede">See the chance your flight arrives 15 or more minutes late, based on 21 million '
     'US flights, airport traffic and the weather forecast.</p>')
form, view = st.columns([5, 7], gap="large")

# ---------- Flight details ----------
with form, st.container(border=True):
    airlines = predictor.airlines
    airline = st.selectbox("Airline", airlines, format_func=lambda c: f"{AIRLINE_NAMES.get(c, c)} ({c})",
                           index=airlines.index("DL") if "DL" in airlines else 0, key="airline")

    # Optional: fill in details from a flight number
    col_num, col_find = st.columns([3, 2], vertical_alignment="bottom")
    col_num.text_input("Flight number (optional)", placeholder="e.g. 1234", key="flight_number",
                       help="Fills in the route and times this flight usually has. "
                            "Check them against your ticket.")
    col_find.button("Look up", width="stretch", on_click=look_up_flight)
    if "lookup_message" in st.session_state:
        st.warning(st.session_state.pop("lookup_message"))
    legs = st.session_state.get("legs")
    if legs is not None and len(legs) > 1:
        labels = [f"{r.ORIGIN_AIRPORT} → {r.DESTINATION_AIRPORT}, departs {to_time(r.SCHEDULED_DEPARTURE):%H:%M}"
                  for r in legs.itertuples()]
        st.radio("Which leg?", range(len(labels)), format_func=labels.__getitem__, key="leg_choice",
                 on_change=use_leg)

    airports = sorted(predictor.airports, key=airport_label)
    origin = st.selectbox("From", airports, key="origin", format_func=airport_label, on_change=route_changed)
    dest = st.selectbox("To", airports, key="dest", format_func=airport_label, on_change=route_changed)
    flight_date = st.date_input("Date", key="flight_date", min_value=today)
    c3, c4 = st.columns(2)
    dep = c3.time_input("Departs (local time)", key="dep", step=300)
    arr = c4.time_input("Arrives (local time)", key="arr", step=300)
    if origin == dest:
        st.session_state.showing_result = False
        st.error("Origin and destination must be different.")
        st.stop()
    clicked = st.button("Predict", type="primary", width="stretch")

# ---------- Prediction ----------
result = None
if clicked | st.session_state.pop("predict_again", False):
    days_out = (flight_date - today).days
    weather = None
    with view:
        if days_out < FORECAST_DAYS:
            with st.spinner("Getting the weather forecast…"):
                try:
                    weather = get_forecast((origin, dest))
                except Exception:
                    st.warning("Couldn't reach the weather service; predicting without weather.")
    flight = (airline, origin, dest, flight_date, hhmm(dep), hhmm(arr))
    weather = weather if weather is not None else pd.DataFrame()
    result = predictor.predict(*flight, weather=weather)
    by_hour = predictor.risk_by_hour(*flight, weather=weather)

st.session_state.showing_result = result is not None

airline_name = AIRLINE_NAMES.get(airline, airline)
with view:
    if result:
        p = result["probability"]
        verdict, color = risk_level(p)
        has_route = result["route_rate"] is not None
        typical = result["route_rate"] if has_route else result["airline_rate"]
        points = round((p - typical) * 100)
        scope = f"{origin} to {dest}" if has_route else airline_name
        if points == 0:
            versus = "About the same as"
        else:
            versus = (f'<b style="color:{HIGH if points > 0 else LOW}">{"▲" if points > 0 else "▼"} {abs(points)} '
                      f'{"point" if abs(points) == 1 else "points"} {"above" if points > 0 else "below"}</b>')
        html(f'<div class="risk"><div class="number" style="color:{color}">{p:.0%}</div><div>'
             f'<div class="verdict">{verdict}</div>'
             f'<div class="note">{versus} the typical {typical:.0%} for {scope}</div></div></div>')
        if not result["has_weather"]:
            st.info("No weather forecast is available for this flight, so this uses the schedule and season "
                    f"only. Forecasts reach {FORECAST_DAYS} days ahead; check again closer to the trip.")
        if result["route_flights"] == 0:
            st.info(f"No {origin} to {dest} flights in our 2023–2025 data, so this estimate is rougher.")

    route_map(predictor, origin, dest, key="route_map", on_route_change=route_dragged)
    route = predictor.route_info(origin, dest)
    if route is not None:
        html(f'<div class="facts"><div><strong>{route["DELAY_RATE"]:.0%}</strong>'
             f'<span class="muted">of flights on this route arrive late</span></div>'
             f'<div><strong>{predictor.airline_rates[airline]:.0%}</strong>'
             f'<span class="muted">of all {airline_name} flights arrive late</span></div>'
             f'<div><strong>{route["DISTANCE"]:,.0f} mi</strong>'
             f'<span class="muted">{route["FLIGHTS"]:,.0f} past flights studied</span></div></div>')

if result:
    st.space("small")
    left, right = st.columns([5, 7], gap="large")
    with left:
        # What pushed the prediction up or down (model contributions, grouped)
        factors = [(name, v) for name, v in result["factors"] if abs(v) >= 0.05][:5]
        if factors:
            html('<div class="heading">What\'s driving this</div>' + "".join(
                f'<div class="factor"><span>{name}</span><b style="color:{HIGH if v > 0 else LOW}">'
                f'{"▲ raises" if v > 0 else "▼ lowers"} the risk</b></div>' for name, v in factors))
        if result["has_weather"]:
            html('<div class="heading" style="margin-top:1.2rem">Forecast for your flight</div>'
                 f'<div class="factor"><span>{origin} at departure</span>'
                 f'<span class="muted">{weather_text(result["inputs"], "ORIGIN")}</span></div>'
                 f'<div class="factor"><span>{dest} at arrival</span>'
                 f'<span class="muted">{weather_text(result["inputs"], "DEST")}</span></div>')
    with right:
        html('<div class="heading">Chance of delay by departure time</div>'
             '<div class="muted">The same trip on the same day, leaving at other hours. '
             'Your flight is the bright bar.</div>')
        by_hour["TIME"] = by_hour["HOUR"].map(hour_label)
        chart = alt.Chart(by_hour).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("TIME:N", sort=None, title=None, scale=alt.Scale(paddingInner=0.25),
                    axis=alt.Axis(labelAngle=0, labelOverlap=True, ticks=False, domainColor="#274256",
                                  labelColor=MUTED)),
            y=alt.Y("PROBABILITY:Q", title=None, axis=alt.Axis(format=".0%", tickCount=4, domain=False, ticks=False,
                                                               gridColor="#1D3648", labelColor=MUTED)),
            color=alt.condition("datum.SELECTED", alt.value(ACCENT), alt.value(BAR)),
            tooltip=[alt.Tooltip("TIME:N", title="Leaving around"),
                     alt.Tooltip("PROBABILITY:Q", title="Chance of delay", format=".0%")])
        st.altair_chart(chart.properties(height=270), width="stretch")

st.space("small")
st.caption("Estimates from historical patterns, not a guarantee. Doesn't predict cancellations, "
           "and doesn't yet use live flight status. Weather data by [Open-Meteo.com](https://open-meteo.com/) "
           "(CC BY 4.0); flight data from the US Bureau of Transportation Statistics.")
