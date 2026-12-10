from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent / 'data'
POLL = 'AP Top 25'
KEYS = ['season', 'team']
FEATURES = ['incoming_transfers', 'avg_transfer_rating', 'avg_transfer_stars', 'outgoing_transfers', 'net_transfers', 'cluster']


# standardize season numbers and team names
def normalize(df):
    df['season'] = pd.to_numeric(df['season']).astype(int)
    df['team'] = df['team'].str.strip()
    return df

def main():
    # load and filter transfer data
    transfers = normalize(pd.read_csv(DATA / 'team_transfer_clusters.csv'))
    transfers = transfers[transfers['season'].between(2021, 2025)]
    transfers = transfers[KEYS + FEATURES]
    # lists to store initial and final rankings
    initial = []
    final = []
    # collect rankings for each season
    for year in range(2021, 2026):
        # load ranking data
        path = DATA / f'rankings_{year}.csv'
        if not path.exists():
            path = DATA / f'ranking_{year}.csv'
        rankings = pd.read_csv(path)
        # standardize season numbers and team names
        rankings = rankings.rename(columns={'school': 'team'})
        rankings = normalize(rankings)
        # keep only regular-season AP Top 25 rankings
        rankings = rankings[
            (rankings['season'] == year) &
            (rankings['seasonType'].str.strip().str.lower() == 'regular') &
            (rankings['poll'].str.strip() == POLL)
        ]
        if rankings.empty:
            raise ValueError(f'{year}: no regular-season rankings for {POLL}')
        # convert week and rank to numeric values
        rankings['week'] = pd.to_numeric(rankings['week'])
        rankings['rank'] = pd.to_numeric(rankings['rank'])
        # identify the first and last ranking weeks
        first = rankings['week'].min()
        last = rankings['week'].max()
        print(f'{year}: initial week {first}, final week {last}')
        # initial rankings
        initial_rankings = rankings[rankings['week'] == first]
        initial_rankings = initial_rankings[KEYS + ['rank']]
        initial_rankings = initial_rankings.rename(columns={'rank': 'initial_rank'}).drop_duplicates()
        # final rankings
        final_rankings = rankings[rankings['week'] == last]
        final_rankings = final_rankings[KEYS + ['rank']]
        final_rankings = final_rankings.rename(columns={'rank': 'final_rank'}).drop_duplicates()
        # add each season rankings
        initial.append(initial_rankings)
        final.append(final_rankings)
    # combine rankings 
    initial = pd.concat(initial, ignore_index=True)
    final = pd.concat(final, ignore_index=True)
    # merge transfer data with initial and final rankings
    merged = transfers.merge(initial, on=KEYS, how='outer', validate='one_to_one')
    merged = merged.merge(final, on=KEYS, how='outer', validate='one_to_one')
    # assign rank 26 to teams
    merged['initial_rank'] = merged['initial_rank'].fillna(26)
    merged['final_rank'] = merged['final_rank'].fillna(26)
    # verify each season contains exactly ranks 1 through 25
    for year, group in merged.groupby('season'):
        for col in ['initial_rank', 'final_rank']:
            ranks = sorted(group[group[col] <= 25][col])
            if ranks != list(range(1, 26)):
                raise ValueError(f'{year}: invalid {col}')
    # convert rankings to integers
    merged['initial_rank'] = merged['initial_rank'].astype(int)
    merged['final_rank'] = merged['final_rank'].astype(int)

    # final dataset
    merged['poll'] = POLL
    merged = merged[KEYS + FEATURES + ['poll', 'initial_rank', 'final_rank']]
    merged = merged.sort_values(['season', 'initial_rank', 'team'])
    merged.to_csv(DATA / 'ranking_regression_data.csv', index=False)
    print(f'Saved {len(merged)} rows')

if __name__ == '__main__':
    main()