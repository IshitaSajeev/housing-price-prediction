\# Bengaluru House Price Prediction



A regression project that predicts house prices in Bengaluru from area, size, bedrooms, bathrooms and balconies.



\*\*Personal project\*\* built to practise the end-to-end machine learning workflow: data cleaning, outlier handling, feature encoding, model comparison and evaluation.



\## Dataset

Bengaluru House Price Data (Kaggle), 13,320 rows and 9 columns. Prices are in lakhs of rupees.



\## Data cleaning (13,320 rows → 10,224 rows)

| Step | Result |

|---|---|

| Dropped `society` (41% missing) and `availability` | 2 columns removed |

| Filled missing `balcony` with the median | 609 values filled |

| Dropped rows missing `location`, `size` or `bath` | 74 rows removed |

| Converted `total\_sqft` to numbers (ranges like "2100 - 2850" averaged) | 46 rows with unusable units removed |

| Removed rows with under 300 sqft per bedroom (assumption) | 744 rows removed |

| Grouped locations with 10 or fewer listings into "other" (assumption) | 1,202 → 224 locations |

| Removed price-per-sqft outliers within each location (beyond 1 std) | 2,139 rows removed |

| Removed rows where bathrooms ≥ bedrooms + 2 | 93 rows removed |



`price\_per\_sqft` was used only for outlier detection and was dropped before training, because it is calculated from the target price (data leakage).



\## Results

Baseline = always predicting the average price. MAE is in lakhs.



| Model | R² (test split) | MAE | R² (5-fold shuffled CV) |

|---|---|---|---|

| Baseline | -0.001 | 46.72 | n/a |

| Linear Regression | 0.799 | 18.79 | 0.790 |

| Random Forest | 0.793 | 17.66 | 0.736 |

| Gradient Boosting | 0.801 | 19.08 | 0.729 |



Linear Regression was the most stable model in cross-validation, so I kept it. Ridge regression with grid search (alpha 0.01 to 100) scored 0.791 against 0.790, which is no meaningful gain.



\## Lessons learned

\- My first cross-validation gave unstable scores (0.54 to 0.78) because the data was sorted by location and the folds were not shuffled. Using shuffled folds fixed it.



\## Limitations

\- Outlier and location-grouping rules were learned from the full dataset before splitting, which is a mild leak. A better version would learn them from training rows only.

\- The 1-standard-deviation outlier rule removed about 17% of rows. A gentler rule is worth testing.

\- The 300 sqft-per-bedroom and 10-listing thresholds are judgement calls.

\- `area\_type` was left out of the model to keep it simple.



\## How to run

```

pip install pandas numpy matplotlib scikit-learn jupyter

jupyter notebook

```

Open `housing\_price\_prediction.ipynb` and choose Kernel → Restart \& Run All.

