
import os
import glob
import pandas as pd

DATA_DIR = "data"

OUTPUT_FILE = os.path.join(
    DATA_DIR, "team_transfer_features.csv"
)

# Read all transfer CSV files
files = [
    os.path.join(DATA_DIR, f"transfers_{year}.csv")
    for year in range(2021, 2026)
]

all_data = []

for file in files:
    df = pd.read_csv(file)

    if df.empty:
        continue

    all_data.append(df)

if not all_data:
    raise ValueError("No transfer data found.")

transfers = pd.concat(all_data, ignore_index=True)

# Clean team names
for col in ["origin", "destination"]:
    transfers[col] = (
        transfers[col]
        .astype("string")
        .str.strip()
    )

# Convert ratings to numeric
transfers["rating"] = pd.to_numeric(
    transfers["rating"], errors="coerce"
)

transfers["stars"] = pd.to_numeric(
    transfers["stars"], errors="coerce"
)

# Incoming transfers by team and season
incoming = (
    transfers.dropna(subset=["destination"])
    .groupby(["season", "destination"])
    .agg(
        incoming_transfers=("destination", "size"),
        avg_transfer_rating=("rating", "mean"),
        avg_transfer_stars=("stars", "mean")
    )
    .reset_index()
    .rename(columns={"destination": "team"})
)

# Outgoing transfers by team and season
outgoing = (
    transfers.dropna(subset=["origin"])
    .groupby(["season", "origin"])
    .agg(
        outgoing_transfers=("origin", "size")
    )
    .reset_index()
    .rename(columns={"origin": "team"})
)

# Merge incoming and outgoing data
team_features = pd.merge(
    incoming,
    outgoing,
    on=["season", "team"],
    how="outer"
)

# Fill missing transfer counts with zero
team_features["incoming_transfers"] = (
    team_features["incoming_transfers"]
    .fillna(0)
    .astype(int)
)

team_features["outgoing_transfers"] = (
    team_features["outgoing_transfers"]
    .fillna(0)
    .astype(int)
)

# Calculate net transfers
team_features["net_transfers"] = (
    team_features["incoming_transfers"] -
    team_features["outgoing_transfers"]
)

# Sort
team_features = team_features.sort_values(
    ["season", "team"]
).reset_index(drop=True)

# Save CSV
team_features.to_csv(OUTPUT_FILE, index=False)

print(f"Saved {len(team_features)} rows to {OUTPUT_FILE}")
print(team_features.head(10))
