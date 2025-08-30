import numpy as np
import pandas as pd
from datetime import date, timedelta
import random
import os

cities = [
    {"station": "PA001", "city": "Philadelphia", "county": "Philadelphia", "lat": 39.9526, "lon": -75.1652},
    {"station": "PA002", "city": "Pittsburgh", "county": "Allegheny", "lat": 40.4406, "lon": -79.9959},
    {"station": "PA003", "city": "Harrisburg", "county": "Dauphin", "lat": 40.2732, "lon": -76.8867},
    {"station": "PA004", "city": "Erie", "county": "Erie", "lat": 42.1292, "lon": -80.0851},
    {"station": "PA005", "city": "Allentown", "county": "Lehigh", "lat": 40.6026, "lon": -75.4899},
]

def seasonal_temp(day_of_year, base, amplitude=12, phase_shift=170):
    # simple sinusoidal seasonal cycle peaking around mid-year
    return base + amplitude * np.sin(2 * np.pi * (day_of_year - phase_shift) / 365.0)

def generate_row(d, c):
    doy = d.timetuple().tm_yday
    season_mean = seasonal_temp(doy, base=8)  # base for PA
    # city modifier small offset
    city_offset = {"Philadelphia": 1.5, "Pittsburgh": -1.0, "Harrisburg": 0.0, "Erie": -2.0, "Allentown": 0.5}
    mean_temp = season_mean + city_offset.get(c["city"], 0.0)
    t_min = round(np.random.normal(loc=mean_temp - 6, scale=2.0), 1)
    t_max = round(max(t_min + 1.0, np.random.normal(loc=mean_temp + 6, scale=2.5)), 1)
    # precipitation probability depends on season
    precip_prob = 0.25 if 3 <= d.month <= 9 else 0.18
    precip_mm = round(np.random.exponential(scale=3.0) if random.random() < precip_prob else 0.0, 1)
    wind_kph = round(abs(np.random.normal(loc=12, scale=6)), 1)
    humidity = int(min(100, max(20, np.random.normal(loc=65 if precip_mm > 0 else 55, scale=12))))
    # conditions
    if precip_mm >= 5 and d.month in (12,1,2):
        cond = "Snow"
    elif precip_mm > 0 and precip_mm < 5 and d.month in (12,1,2):
        cond = "Light Snow"
    elif precip_mm > 0 and random.random() < 0.4:
        cond = "Thunderstorm" if random.random() < 0.15 else "Showers"
    elif precip_mm > 0:
        cond = "Light Rain"
    else:
        cond = random.choice(["Sunny", "Partly Cloudy", "Cloudy", "Clear"])
    return {
        "date": d.isoformat(),
        "station": c["station"],
        "city": c["city"],
        "county": c["county"],
        "lat": c["lat"],
        "lon": c["lon"],
        "temp_max_C": t_max,
        "temp_min_C": t_min,
        "precip_mm": precip_mm,
        "wind_kph": wind_kph,
        "humidity_pct": humidity,
        "conditions": cond,
    }

def generate(start_date="2025-01-01", end_date="2025-12-31", out_csv="pa_weather_generated.csv"):
    start = pd.to_datetime(start_date).date()
    end = pd.to_datetime(end_date).date()
    rows = []
    d = start
    while d <= end:
        for c in cities:
            rows.append(generate_row(d, c))
        d += timedelta(days=1)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Wrote {len(df)} rows to {out_csv}")
    return df

if __name__ == "__main__":
    # example: save to workspace data folder
    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "pa_weather_2025.csv")
    out_path = os.path.abspath(out_path)
    df = generate("2025-01-01", "2025-12-31", out_csv=out_path)