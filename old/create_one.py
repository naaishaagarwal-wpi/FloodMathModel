import pandas as pd
import numpy as np
import requests
from tqdm import tqdm
from datetime import timedelta
import os
import time

# ===============================
# USER SETTINGS
# ===============================

FEMA_FILE = "FimaNfipClaimsV2.parquet"

NOAA_TOKEN = "celVNyuPtYYAxuRFRMhTFXYTvkpohYBw"
STATION_ID = "GHCND:USW00012960"
DATASET_ID = "GHCND"
DATATYPE_ID = "PRCP"

EVENT_GAP_DAYS = 7

headers = {"token": NOAA_TOKEN}

# ===============================
# STEP 1 — LOAD & FILTER FEMA DATA
# ===============================

print("Loading FEMA data...")

df = pd.read_parquet(FEMA_FILE)
df.columns = df.columns.str.lower()

houston = df[
    (df["latitude"].between(29.4, 30.2)) &
    (df["longitude"].between(-95.8, -94.8))
].copy()

houston["dateofloss"] = pd.to_datetime(houston["dateofloss"])

houston["total_loss"] = (
    houston["amountpaidonbuildingclaim"].fillna(0) +
    houston["amountpaidoncontentsclaim"].fillna(0) +
    houston["amountpaidonincreasedcostofcomplianceclaim"].fillna(0)
)

houston = houston[["dateofloss", "total_loss"]]
houston = houston.sort_values("dateofloss")

print(f"Total Houston claims: {len(houston)}")

if houston.empty:
    print("No Houston data found after filtering.")
    exit()

# ===============================
# STEP 2 — CLUSTER FLOOD EVENTS
# ===============================

events = []
current_event = [houston.iloc[0]]

for i in range(1, len(houston)):
    prev_date = houston.iloc[i - 1]["dateofloss"]
    curr_date = houston.iloc[i]["dateofloss"]

    if (curr_date - prev_date).days <= EVENT_GAP_DAYS:
        current_event.append(houston.iloc[i])
    else:
        events.append(pd.DataFrame(current_event))
        current_event = [houston.iloc[i]]

events.append(pd.DataFrame(current_event))

print(f"Identified {len(events)} flood events")

# ===============================
# STEP 3 — AGGREGATE LOSS
# ===============================

event_data = []

for event in events:
    event_data.append({
        "start_date": event["dateofloss"].min(),
        "end_date": event["dateofloss"].max(),
        "total_loss": event["total_loss"].sum(),
        "claim_count": len(event)
    })

events_df = pd.DataFrame(event_data)

# ===============================
# STEP 4 — DOWNLOAD ALL DAILY RAINFALL ONCE
# ===============================

RAIN_CACHE = "houston_daily_rainfall.csv"

if not os.path.exists(RAIN_CACHE):

    print("Downloading historical rainfall from NOAA...")

    min_year = events_df["start_date"].dt.year.min()
    max_year = events_df["end_date"].dt.year.max()

    all_rain = []

    for year in range(min_year, max_year + 1):

        print(f"Pulling rainfall for {year}...")

        url = "https://www.ncei.noaa.gov/cdo-web/api/v2/data"

        params = {
            "datasetid": DATASET_ID,
            "stationid": STATION_ID,
            "datatypeid": DATATYPE_ID,
            "startdate": f"{year}-01-01",
            "enddate": f"{year}-12-31",
            "limit": 1000,
            "units": "metric"
        }

        response = requests.get(url, headers=headers, params=params)

        if response.status_code != 200:
            print("NOAA error:", response.text)
            continue

        data = response.json()

        if "results" not in data:
            continue

        df_year = pd.DataFrame(data["results"])


        df_year["date"] = pd.to_datetime(df_year["date"])
        df_year["precip_inches"] = df_year["value"] / 25.4


        all_rain.append(df_year[["date", "precip_inches"]])

        time.sleep(0.5)  # polite rate limit


    rain_df = pd.concat(all_rain)
    rain_df.to_csv(RAIN_CACHE, index=False)

else:
    print("Loading cached rainfall data...")
    rain_df = pd.read_csv(RAIN_CACHE)
    rain_df["date"] = pd.to_datetime(rain_df["date"])

print("Rainfall data ready.")

# ===============================
# STEP 5 — COMPUTE EVENT RAINFALL LOCALLY
# ===============================

total_rain_list = []
max_rain_list = []

for _, row in events_df.iterrows():

    start_buffer = row["start_date"] - timedelta(days=1)
    end_buffer = row["end_date"] + timedelta(days=1)

    event_rain = rain_df[
        (rain_df["date"] >= start_buffer) &
        (rain_df["date"] <= end_buffer)
    ]

    total_rain_list.append(event_rain["precip_inches"].sum())
    max_rain_list.append(event_rain["precip_inches"].max())

events_df["total_rainfall_inches"] = total_rain_list
events_df["max_daily_rainfall_inches"] = max_rain_list

# ===============================
# STEP 6 — EXPORT
# ===============================

events_df = events_df.dropna(subset=["total_rainfall_inches"])
events_df.to_csv("houston_flood_model_dataset.csv", index=False)

print("Pipeline complete.")
print(events_df.head())
