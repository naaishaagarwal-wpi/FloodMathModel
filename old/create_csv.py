import pandas as pd
import numpy as np
import requests
from tqdm import tqdm
from datetime import timedelta

# ===============================
# USER SETTINGS
# ===============================

FEMA_FILE = "FimaNfipClaimsV2.parquet"
COUNTY_NAME = "HARRIS"
STATE_CODE = "TX"

NOAA_TOKEN = "celVNyuPtYYAxuRFRMhTFXYTvkpohYBw"
STATION_ID = "GHCND:USW00012960"  # Houston IAH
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
    start_date = event["dateofloss"].min()
    end_date = event["dateofloss"].max()
    total_loss = event["total_loss"].sum()
    claim_count = len(event)

    event_data.append({
        "start_date": start_date,
        "end_date": end_date,
        "total_loss": total_loss,
        "claim_count": claim_count
    })

events_df = pd.DataFrame(event_data)

# ===============================
# STEP 4 — NOAA RAINFALL FUNCTION
# ===============================

def get_noaa_daily_precip(start_date, end_date):

    url = "https://www.ncei.noaa.gov/cdo-web/api/v2/data"

    params = {
        "datasetid": DATASET_ID,
        "stationid": STATION_ID,
        "datatypeid": DATATYPE_ID,
        "startdate": start_date.strftime("%Y-%m-%d"),
        "enddate": end_date.strftime("%Y-%m-%d"),
        "limit": 1000,
        "units": "metric"
    }

    response = requests.get(url, headers=headers, params=params)

    if response.status_code != 200:
        print("NOAA API error:", response.text)
        return np.nan, np.nan

    data = response.json()

    if "results" not in data:
        return np.nan, np.nan

    df = pd.DataFrame(data["results"])

    # NOAA PRCP is tenths of mm
    df["precip_mm"] = df["value"] / 10
    df["precip_inches"] = df["precip_mm"] / 25.4

    total_rain = df["precip_inches"].sum()
    max_daily_rain = df["precip_inches"].max()

    return total_rain, max_daily_rain

# ===============================
# STEP 5 — ADD RAINFALL TO EVENTS
# ===============================

total_rain_list = []
max_rain_list = []

for _, row in tqdm(events_df.iterrows(), total=len(events_df)):

    # Expand window by 1 day buffer (captures storm buildup)
    start_buffer = row["start_date"] - timedelta(days=1)
    end_buffer = row["end_date"] + timedelta(days=1)

    total_rain, max_rain = get_noaa_daily_precip(start_buffer, end_buffer)

    total_rain_list.append(total_rain)
    max_rain_list.append(max_rain)

events_df["total_rainfall_inches"] = total_rain_list
events_df["max_daily_rainfall_inches"] = max_rain_list

# ===============================
# STEP 6 — CLEAN & EXPORT
# ===============================

events_df = events_df.dropna(subset=["total_rainfall_inches"])

events_df.to_csv("houston_flood_model_dataset.csv", index=False)

print("Pipeline complete.")
print(events_df.head())
