
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

START_YEAR = 2014
END_YEAR = 2023

os.makedirs("figures", exist_ok=True)

results = []

for year in range(START_YEAR, END_YEAR + 1):
    file_path = f"data/rankings_{year}.csv"

    if not os.path.exists(file_path):
        print(f"Missing file: {file_path}")
        continue

    df = pd.read_csv(file_path)

    # Only use regular season rankings
    df = df[df["seasonType"] == "regular"].copy()

    # Process each poll separately
    for poll_name, poll_df in df.groupby("poll"):

        # Find the first and last available weeks
        weeks = sorted(poll_df["week"].dropna().unique())

        if len(weeks) < 2:
            continue

        first_week = weeks[0]
        last_week = weeks[-1]

        first_rankings = poll_df[
            poll_df["week"] == first_week
        ]

        last_rankings = poll_df[
            poll_df["week"] == last_week
        ]

        # Merge all teams appearing in either ranking
        comparison = pd.merge(
            first_rankings[["school", "rank"]],
            last_rankings[["school", "rank"]],
            on="school",
            how="outer",
            suffixes=("_first", "_last")
        )

        # Assign unranked teams rank 26
        comparison["rank_first"] = (
            comparison["rank_first"].fillna(26)
        )
        comparison["rank_last"] = (
            comparison["rank_last"].fillna(26)
        )

        # Calculate Euclidean distance
        distance = np.sqrt(
            np.sum(
                (comparison["rank_first"] -
                 comparison["rank_last"]) ** 2
            )
        )

        results.append({
            "season": year,
            "poll": poll_name,
            "first_week": first_week,
            "last_week": last_week,
            "euclidean_distance": distance
        })

results_df = pd.DataFrame(results)

# Save results to CSV
results_df.to_csv(
    "data/ranking_distances_2014_2023.csv",
    index=False
)

# Plot distances by season
plt.figure(figsize=(12, 6))

for poll_name, group in results_df.groupby("poll"):
    group = group.sort_values("season")

    plt.plot(
        group["season"],
        group["euclidean_distance"],
        marker="o",
        label=poll_name
    )

plt.xlabel("Season")
plt.ylabel("Euclidean Distance")
plt.title("First vs Last Regular-Season Rankings (2014–2023)")
plt.xticks(range(START_YEAR, END_YEAR + 1))
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save figure
plt.savefig(
    "figures/ranking_distances_2014_2023.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
