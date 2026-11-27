# housing-price-explainability

[![ci](https://github.com/MoustafaMZaalouk/housing-price-explainability/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MoustafaMZaalouk/housing-price-explainability/actions/workflows/ci.yml)

Predicting median house value for California block groups (1990 Census) with a linear model, a random forest and gradient boosting. The point of the project is how much the answer depends on how you validate: random folds against whole geographic regions held out. It also adds permutation importance and 80% prediction intervals. CPU only, about 1 minute after a 0.5 MB download.

This is an AI-assisted educational project written by a student. It is not a valuation tool and not client work. The data is from 1990 and says nothing about current prices.

## Results (20,640 block groups, 5-fold CV, mean (std over folds))

| validation | model | MAE (USD) | RMSE (USD) | R2 |
|---|---|---|---|---|
| random_kfold | `linear_regression` | 52,134 (395) | 71,230 | 0.619 (0.009) |
| random_kfold | `random_forest` | 32,990 (419) | 50,358 | 0.809 (0.007) |
| random_kfold | `hist_gradient_boosting` | 29,960 (549) | 45,369 | 0.845 (0.006) |
| spatial_block_kfold | `linear_regression` | 55,500 (6,571) | 74,193 | 0.534 (0.061) |
| spatial_block_kfold | `random_forest` | 51,522 (8,609) | 69,970 | 0.575 (0.113) |
| spatial_block_kfold | `hist_gradient_boosting` | 48,644 (6,674) | 66,672 | 0.613 (0.097) |

80% prediction interval from 10th and 90th percentile gradient boosting (nominal coverage 0.80):

| validation | observed coverage | mean width (USD) |
|---|---|---|
| random_kfold | 0.735 (0.008) | 93,677 |
| spatial_block_kfold | 0.599 (0.073) | 110,897 |

Permutation importance of the gradient-boosting model: increase in held-out MAE (USD) when one feature is shuffled, averaged over folds and 3 repeats.

| feature | random folds | spatial blocks |
|---|---|---|
| `lat` | 63,260 | 27,060 |
| `lon` | 55,928 | 22,607 |
| `income` | 31,721 | 24,769 |
| `people_per_household` | 12,892 | 9,839 |
| `rooms_per_household` | 5,033 | 3,367 |
| `age` | 3,535 | 2,282 |
| `bedroom_ratio` | 3,222 | 2,352 |
| `households` | 756 | 454 |

Plot: `results/explainability.png`. Raw numbers: `results/results.json`.

## How to read this
- Random folds are much too optimistic. Gradient boosting gets R2 0.85 with random folds and 0.61 when 1 degree by 1 degree geographic blocks are held out, and its MAE rises from about 30,000 to about 49,000 USD. Neighbouring block groups are near-duplicates of each other, so random folds let the model look up its neighbours.
- With spatial folds the three models are close and the fold-to-fold std (about 7,000 USD MAE) is as large as the differences between models. This repo does not run a paired test, so it does not show that gradient boosting beats the linear model for new regions.
- The prediction intervals do not reach their nominal 80% coverage: 0.74 with random folds and 0.60 with spatial blocks. They are too narrow, especially for unseen regions. They are shown as a warning, not as calibrated intervals.
- Latitude and longitude are the top features. They are correlated with each other and with income, and permutation importance splits credit among correlated features unreliably, so read the ranking loosely. It does not say what causes prices.
- 4.7% of the target values sit at the data's cap of 500,001 USD, which understates the error on expensive areas and flattens the top of the price range.
- Geographic blocks are a simple 1 degree grid. Other block sizes would give different numbers. One run of 5 folds, fixed hyperparameters, no tuning.

## Data
Not included. `make run` downloads `houses.zip` from StatLib at Carnegie Mellon and checks its SHA-256 (`8b18f0...7d7`). The data is from Pace, R. K. and Barry, R. (1997), "Sparse Spatial Autoregressions", Statistics and Probability Letters 33, 291-297. I did not find an explicit license on the StatLib page, so please cite the paper and check the source before reuse. Code here is MIT only.

## Run
```
pip install -r requirements.txt
make test     # 5 tests; downloads the dataset once
make smoke    # 3-fold run
make run      # full run, rewrites results/
```

## Layout
`src/housingx/` data, run | `tests/` | `results/` committed output of the last full run | `.github/workflows/ci.yml`

## License
MIT, code only. Copyright Moustafa Mouhamed Zaalouk.
