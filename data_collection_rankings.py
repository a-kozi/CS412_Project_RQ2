import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("CFBD_API_KEY")
BASE_URL = "https://api.collegefootballdata.com"
HEADERS = {"Authorization": f"Bearer {API_KEY}", "Accept": "application/json"}

# specify dates
START_YEAR = 2014
END_YEAR = 2025

COLUMNS = ["season", "seasonType", "week", "poll", "isFinal", 
           "rank", "teamId", "school", "conference", "firstPlaceVotes", "points"]

# GET rankings data
def get_rankings_data(year):
    url = f"{BASE_URL}/rankings"
    response = requests.get(url, headers=HEADERS, params={"year": year, "seasonType": "regular"}, timeout=30)
    response.raise_for_status()
    return response.json()

# flatten rankings from json format to CSV
def flatten_rankings(data):
    rows = []
    for week_data in data:
        for poll in week_data.get("polls", []):
            for team in poll.get("ranks", []):
                rows.append({
                    "season": week_data.get("season"),
                    "seasonType": week_data.get("seasonType"),
                    "week": week_data.get("week"),
                    "poll": poll.get("poll"),
                    "isFinal": poll.get("isFinal"),
                    "rank": team.get("rank"),
                    "teamId": team.get("teamId"),
                    "school": team.get("school"),
                    "conference": team.get("conference"),
                    "firstPlaceVotes": team.get("firstPlaceVotes"),
                    "points": team.get("points")
                })
    return pd.DataFrame(rows, columns=COLUMNS)

def main():
    if not API_KEY:
        raise ValueError("CFBD_API_KEY is missing")
    os.makedirs("data", exist_ok=True)

    for year in range(START_YEAR, END_YEAR + 1):
        print(f"Downloading rankings for {year}...", flush=True)
        try:
            data = get_rankings_data(year)
            df = flatten_rankings(data)

            df = df.sort_values(["season", "seasonType", "week", "poll", "rank"]).reset_index(drop=True)

            output_path = f"data/rankings_{year}.csv"
            df.to_csv(output_path, index=False)

            print(
                f"{year}: Saved {len(df)} rows "
                f"to {output_path}"
            )

        except requests.exceptions.RequestException as e:
            print(f"Error fetching {year}: {e}")
        time.sleep(1)

if __name__ == "__main__":
    main()
