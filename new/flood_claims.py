import requests
import pandas as pd
import time

# FEMA NFIP Claims API base
BASE_URL = "https://www.fema.gov/api/open/v2/FimaNfipClaims"

# Flood related cause codes to filter
FLOOD_CAUSE_CODES = ["1","2","3","4","A"]

def fetch_claims_batch(skip, top=10000):
    """Fetch a batch of claims from the FEMA API with skip and top for pagination."""
    params = {
        "$top": top,
        "$skip": skip,
        "$filter": "buildingDamageAmount gt 0"
                  " and causeOfDamage in ({})".format(
                      ",".join(f"'{c}'" for c in FLOOD_CAUSE_CODES
                  ))
    }
    response = requests.get(BASE_URL, params=params)
    response.raise_for_status()
    return response.json()

def main():
    aggregated = {}

    skip = 0
    batch_size = 10000

    while True:
        print(f"Fetching records (skip={skip})...")
        data = fetch_claims_batch(skip, batch_size)

        if "FimaNfipClaims" not in data or not data["FimaNfipClaims"]:
            # no more records
            break

        for claim in data["FimaNfipClaims"]:
            year = claim.get("yearOfLoss")
            county = claim.get("countyCode")
            damage = claim.get("buildingDamageAmount", 0)

            if year is None or county is None:
                continue

            key = (year, county)

            # init if not present
            if key not in aggregated:
                aggregated[key] = {"count": 0, "total_loss": 0}

            aggregated[key]["count"] += 1
            aggregated[key]["total_loss"] += int(damage)

        skip += batch_size
        time.sleep(0.2)  # be gentle with the API

    # Convert to a DataFrame
    rows = []
    for (year, county), stats in aggregated.items():
        rows.append({
            "year": year,
            "county_code": county,
            "claim_count": stats["count"],
            "total_building_loss_usd": stats["total_loss"],
        })

    df = pd.DataFrame(rows)
    df.sort_values(by=["year", "county_code"], inplace=True)

    # Write output CSV
    df.to_csv("nfip_flood_building_damage_by_county.csv", index=False)

    print("Aggregation complete.")
    print("Outputfile: nfip_flood_building_damage_by_county.csv")

if __name__ == "__main__":
    main()