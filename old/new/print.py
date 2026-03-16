import xarray as xr

import warnings
#warnings.simplefilter("ignore", category=FutureWarning)

ds = xr.open_dataset("new/CMIP6-LOCA2_Thresholds_WeightedMultiModelMean.ssp370_1950-2100_annual_timeseries_by_county.nc", decode_timedelta=True)
print(ds)