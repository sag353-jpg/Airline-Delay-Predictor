# Will you land on time?

Predicts the chance a US domestic flight arrives 15 or more minutes late. It's trained on about
21 million flights from 2023–2025, together with airport traffic and hourly weather forecasts. The
web app lets you look up a flight, drag the route around a map, and see what's driving the risk.

![The app predicting a Seattle to Los Angeles flight](docs/screenshot.png)

## Results

All models learn from 2023–2024 and are scored on all of 2025 (6.9 million flights), so the test
is always on a year the model hasn't seen. A flight counts as delayed if it arrives 15+ minutes
late, the official US definition; 22% of 2025 flights were.

| Model | ROC-AUC | Avg. precision | Delays caught | On-time flights cleared |
|---|---|---|---|---|
| **XGBoost, day of travel** | **0.835** | **0.704** | 67% | 84% |
| Logistic regression, day of travel | 0.786 | 0.604 | 69% | 74% |
| **XGBoost, at booking** (used by the app) | **0.718** | **0.445** | 65% | 67% |
| Logistic regression, at booking | 0.674 | 0.378 | 68% | 57% |
| Route's historical delay rate | 0.560 | 0.258 | 68% | 40% |
| Always predict "on time" | 0.500 | 0.223 | 0% | 100% |

Each model's cutoff is tuned on held-out 2023–2024 days to catch about 70% of delays. The two
XGBoost models differ in what they know:

- **At booking:** the schedule, airline, route, season, holidays, typical airport traffic and
  the weather forecast.
- **Day of travel, 1 hour before departure:** all of the above, plus the plane's earlier
  flights that day and how delayed both airports have been over the last few hours.

### Catching a data leak

The first version of the day-of model scored 0.850. It used the previous flight's final arrival
delay, but in July 2025, 54% of those flights hadn't landed yet one hour before the next
departure. So the model was partly seeing the answer.

The features now use only what was known at the 1-hour mark:

- the previous flight's actual delay, if it had landed;
- otherwise its departure delay, or how overdue it already was if that's larger;
- otherwise how overdue its departure was.

The score dropped to 0.835. That's the number that reflects real use.

## How it works

**Data**
- [BTS On-Time Performance](https://www.transtats.bts.gov/) records for every domestic flight
  by major US carriers, 2023–2025.
- [Open-Meteo](https://open-meteo.com/)'s archive of past *forecasts*, rather than observed
  weather, so training sees the same kind of numbers the app gets from the live forecast.
- [OurAirports](https://ourairports.com/data/) for airport locations.
- Columns only known after a flight, such as delay causes and actual times, are never used as
  inputs.

**Features**
- Departure and arrival time, day of week, month and days to the nearest major holiday.
- Schedule padding: this flight's planned duration compared with the route's usual one.
- Scheduled departures and arrivals per hour at each airport.
- Hourly and daily weather at the origin at departure and the destination at arrival.
- Day of travel only: the plane's turnaround time, its previous flight's status as described
  above, and recent delays at both airports.

**Models**
- XGBoost with early stopping on held-out days. Whole days go to one side of the split, so one
  storm can't appear in both training and validation.
- Delayed flights are weighted up during training. The app converts the result back to a real
  probability.
- The app's explanations ("Airline lowers the risk") come from the model's per-feature
  contributions (SHAP values), grouped into plain-language factors.

## The app

The app uses the booking-time model. The day-of model needs live flight status (where the
inbound plane is right now), which would need a paid flight data service. The app uses:

- the live Open-Meteo forecast for flights up to 16 days out;
- recent schedules to fill in a route and times from a flight number;
- the same model to show how the risk changes across departure hours that day.

### Run it locally

Requires Python 3.14. On a Mac, XGBoost also needs OpenMP (`brew install libomp`).

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Everything the app needs is in `app_data/`, so it runs without the raw data.

## Retraining

The raw data (about 1 GB) isn't in the repo. Put it in `data/`:

- `bts/ontime_YYYY_MM.zip`: one file per month from BTS's "Reporting Carrier On-Time
  Performance" download.
- `ourairports.csv`: [airports.csv](https://ourairports.com/data/) from OurAirports.
- `airport_traffic.csv`: airport codes, busiest first (columns `IATA_CODE,flights`); this sets
  the order weather is downloaded in.

```sh
pip install -r requirements-train.txt
python weather.py           # weather history per airport; stops at the free-tier limit, rerun to resume
python train.py             # both models and baselines; add "day_of" or "advance" to train one
python predict.py build     # lookup tables for the app
python predict.py export    # copy the model and tables into app_data/
```

A full training run took about 3 hours and peaked at about 31 GB of memory on an Apple
Silicon Mac. `data.py` caches the combined flights as a Parquet file the first time it runs.

| File | What it does |
|---|---|
| `data.py` | Loads the BTS files |
| `weather.py` | Downloads and joins weather |
| `features.py` | Builds all features |
| `train.py` | Trains, evaluates and saves the models |
| `baselines.py` | Baseline models for comparison |
| `predict.py` | Single-flight predictions, lookup tables and app export |
| `app.py` | The Streamlit app |
| `route_map.py`, `route_map.js` | The draggable route map |

## Limitations

- It predicts arrival delays, not cancellations.
- Without live flight status, the app can't see a late inbound plane or a ground stop on the
  day of travel.
- 75 of the 362 airports (all small) had no weather history yet when the models were trained.
- Estimates come from past patterns and aren't guarantees.

## Credits

Flight data: US Bureau of Transportation Statistics. Weather data by
[Open-Meteo.com](https://open-meteo.com/), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Airport data: OurAirports (public
domain).
