import xarray as xr
import pandas as pd

# ————— Step 1: Load your original file —————
ds = xr.open_dataset("climate_models/CMIP6-LOCA2_Thresholds_WeightedMultiModelMean.ssp245_1950-2100_annual_timeseries_by_county.nc", decode_timedelta=True)

# ————— Step 2: Identify rain variables —————
rain_vars = [
    "R1mm",    # # days with precipitation ≥ 1 mm
    "R10mm",   # # heavy rain days ≥ 10 mm
    "R20mm",   # # very heavy rain days ≥ 20 mm
    "R95pDAYS" # days > 95th percentile
]

# Some variables might not exist—filter to ones actually in ds
rain_vars = [v for v in rain_vars if v in ds.data_vars]

# ————— Step 3: Select only these variables plus loc/time —————
ds_rain = ds[rain_vars]

# Also add the coordinate info for location
ds_rain = ds_rain.assign_coords(
    lat=ds["lat"],
    lon=ds["lon"],
    NAME=ds["NAME"]
)

# ————— Step 4: Save a smaller NetCDF with only these variables —————
ds_rain.to_netcdf("climate_models/rainfall_indices_only_245.nc")

# ————— Optional Step 5: Convert to CSV for easier tabular use —————
# Convert to a DataFrame
df = ds_rain.to_dataframe().reset_index()

# Save to CSV
df.to_csv("climate_models/245.csv", index=False)

print("Finished creating smaller dataset!")