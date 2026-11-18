
import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("CFBD_API_KEY")
BASE_URL = "https://api.collegefootballdata.com"

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Accept": "application/json"
}

START_YEAR = 2016
END_YEAR = 2026


def get_transfer_data(year):
    url = f"{BASE_URL}/player/portal"

    response = requests.get(
        url,
        headers=HEADERS,
        params={"year": year},
        timeout=30
    )

    response.raise_for_status()

    return response.json()


def main():
    if not API_KEY:
        raise ValueError("CFBD_API_KEY is missing")

    os.makedirs("data", exist_ok=True)

    for year in range(START_YEAR, END_YEAR + 1):
        try:
            transfers = get_transfer_data(year)

            df = pd.DataFrame(transfers)

            output_path = f"data/transfers_{year}.csv"

            df.to_csv(output_path, index=False)

            print(f"{year}: Saved {len(df)} transfers to {output_path}")

        except requests.exceptions.RequestException as e:
            print(f"Error fetching {year}: {e}")

        time.sleep(1)


if __name__ == "__main__":
    main()
