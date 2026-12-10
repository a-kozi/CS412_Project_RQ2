from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'data/ranking_regression_data.csv'
OUT = ROOT / 'regression_results'

POLL = 'AP Top 25'
KEYS = ['season', 'team']
TRANSFER = ['incoming_transfers', 'outgoing_transfers', 'avg_transfer_rating', 'avg_transfer_stars']
RANK = ['initial_rank']
HISTORICAL_RANK = ['previous_final_rank']
CLUSTER = ['cluster']
FULL = RANK + TRANSFER + CLUSTER


# model evaluation 
def metrics(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    return {
        'MAE': mean_absolute_error(actual, predicted),
        'RMSE': np.sqrt(mean_squared_error(actual, predicted)),
        'Euclidean': np.linalg.norm(actual - predicted),
        'Top25_overlap': np.sum((actual <= 25) & (predicted <= 25)) / 25
    }

# Convert predicted scores into ranking positions
def ranked(data, scores):
    result = data[['season', 'team', 'poll', 'initial_rank', 'final_rank']].copy()
    result['predicted_score'] = scores
    # sort teams from lowest to highest predicted score
    result = result.sort_values(['predicted_score', 'team'])
    # assign ranks
    result['predicted_rank'] = np.minimum(np.arange(1, len(result) + 1), 26)
    return result

# Create a preprocessing and regression pipeline
def pipeline(features, estimator):
    # Separate numerical features from categorical cluster labels
    numeric = [f for f in features if f != 'cluster']
    # fill missing numerical values with the median and standardize features
    transformers = [('numeric', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numeric)]
    # one-hot encode cluster labels because they are categorical
    if 'cluster' in features:
        transformers.append(('cluster', OneHotEncoder(drop='first', handle_unknown='ignore'), CLUSTER))
    return make_pipeline(ColumnTransformer(transformers), estimator)


def main():
    data = pd.read_csv(INPUT)
    data = data.copy()
    # add previous season's final rankings
    previous = data[KEYS + ['final_rank']].copy()
    previous['season'] += 1
    previous = previous.rename(columns={'final_rank': 'previous_final_rank'})
    data = data.merge(previous, on=KEYS, how='left', validate='one_to_one')

    # regenerates transfer strategy clusters
    cluster_model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), KMeans(n_clusters=4, n_init=10, random_state=50))
    # K-means only on training data to prevent data leakage
    cluster_model.fit(data.loc[data['season'] <= 2023, TRANSFER])
    # cluster labels to all seasons, replacing existing clusters
    data['cluster'] = cluster_model.predict(data[TRANSFER])

    # split train, validation and test data
    train = data[data['season'] <= 2023]
    val = data[data['season'] == 2024]
    test = data[data['season'] == 2025]
    print(f'Training records: {len(train)}')
    print(f'Validation records: {len(val)}')
    print(f'Testing records: {len(test)}')


    # models and combinations
    models = {
        'Transfer Linear': TRANSFER,
        'Transfer Cluster Linear': TRANSFER + CLUSTER,
        'Historical Linear': HISTORICAL_RANK + TRANSFER,
        'Multiple Linear': RANK + TRANSFER,
        'Cluster Linear': RANK + CLUSTER,
        'Full Linear': FULL,
        'Historical Full Linear': FULL + HISTORICAL_RANK
    }

    # calculate baseline performance using original rankings
    validation = [{'poll': POLL, 'model': 'Original Baseline', **metrics(val['final_rank'], val['initial_rank'])}]

    # Store trained models and their features
    fitted = {}

    # train and validate each model
    for name, features in models.items():
        # regression algorithm
        estimator = LinearRegression()
        # Create and train the model
        model = pipeline(features, estimator)
        model.fit(train[features], train['final_rank'])

        # Predict validation scores and convert them into rankings
        scores = model.predict(val[features])
        pred = ranked(val, scores)

        # calculate and store validation metrics
        validation.append({'poll': POLL, 'model': name, **metrics(pred['final_rank'], pred['predicted_rank'])})
        # store trained model and feature combination
        fitted[name] = (model, features)


    # compare validation results
    validation = pd.DataFrame(validation).sort_values('RMSE')

    print('\nVALIDATION RESULTS (2024)')
    print(validation.to_string(index=False))
    # select the trained model with the lowest validation RMSE
    winner = validation[validation['model'] != 'Original Baseline'].iloc[0]['model']
    print(f'\nSelected model: {winner}')


    # evaluate the selected model on testing data
    model, features = fitted[winner]

    # Predict and reorder 2025 rankings
    scores = model.predict(test[features])
    pred = ranked(test, scores)
    pred['model'] = winner

    # calculate baseline and selected model performance
    baseline = metrics(test['final_rank'], test['initial_rank'])
    selected = metrics(pred['final_rank'], pred['predicted_rank'])

    # calculate percentage RMSE improvement over original rankings
    improvement = 100 * (baseline['RMSE'] - selected['RMSE']) / baseline['RMSE'] if baseline['RMSE'] != 0 else np.nan

    # Store testing results
    testing = pd.DataFrame([
        {'poll': POLL, 'model': 'Original Baseline', **baseline, 'RMSE_improvement_pct': 0},
        {'poll': POLL, 'model': winner, **selected, 'RMSE_improvement_pct': improvement}
    ])

    print('\nTEST RESULTS (2025)')
    print(testing.to_string(index=False))
    print(f'\nRMSE improvement: {improvement:.2f}%')

    # Display the predicted Top 25 rankings
    print(pred.head(25)[['team', 'initial_rank', 'predicted_rank', 'final_rank']].to_string(index=False))


    # model coefs
    estimator = model.steps[-1][1]
    feature_names = model.steps[0][1].get_feature_names_out()
    values = estimator.coef_
    coefficients = pd.DataFrame({'poll': POLL, 'model': winner, 'feature': feature_names, 'value': values})


    # save results to CSV files
    OUT.mkdir(exist_ok=True)

    validation.to_csv(OUT / 'validation_results_2024.csv', index=False)
    testing.to_csv(OUT / 'test_results_2025.csv', index=False)
    pred.to_csv(OUT / 'predicted_rankings_2025.csv', index=False)
    coefficients.to_csv(OUT / 'selected_model_coefficients.csv', index=False)

    print(f'\nResults saved to {OUT}')


if __name__ == '__main__':
    main()