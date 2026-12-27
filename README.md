# Austin apartment rent per square foot

How much does advertised rent per square foot vary across Austin ZIP codes once we account for room counts and amenities?

Across **231 listings in 8 ZIP codes**, the model estimates lower rents per square foot in all seven ZIP codes compared with 78701. The estimated gap ranges from **$0.46 in 78704** to **$1.23 in 78753**.

## What the model found

The [Python analysis](austin_rent_regression.py) uses ordinary least squares to estimate rent per square foot (`price_per_area`) from bedrooms, bathrooms, eight amenities and ZIP code. Together, these predictors explain **51.1%** of the variation in the sample (adjusted R² = 0.472).

| Comparison, holding other predictors fixed | Estimated change in rent per square foot |
| --- | ---: |
| One additional bedroom | +$0.24 |
| One additional bathroom | −$0.55 |
| ZIP code 78704 compared with 78701 | −$0.46 |
| ZIP code 78753 compared with 78701 | −$1.23 |

These estimates describe associations. For example, the bathroom estimate does not mean that adding a bathroom would reduce an apartment’s total rent. None of the eight amenities showed an individually significant association at the 5% level.

## Results

| CSV file | Contents |
| --- | --- |
| [Coefficient estimates](exercise3_outputs/coefficient_tests.csv) | Estimates, standard errors, t-statistics, p-values and 95% confidence intervals |
| [Model diagnostics](exercise3_outputs/diagnostic_tests.csv) | Model fit and tests of regression assumptions |
| [Variance inflation factors](exercise3_outputs/variance_inflation_factors.csv) | How much overlap with other predictors inflates each coefficient’s variance |

[Full regression summary](exercise3_outputs/regression_summary.txt) · [Written answers for Exercise 3](SMBA26-Exercises-3-Answer.pdf)

## How reliable are the estimates?

The residuals depart from normality (Shapiro–Wilk p < 0.001) and their variance is uneven (Breusch–Pagan p = 0.0068). Treat the conventional p-values and confidence intervals with caution. The bottom-right plot follows the order of the CSV rows, so it cannot establish a time trend.

![Four plots showing residuals against fitted rent, a normal Q-Q plot, the residual distribution and residuals in CSV row order](exercise3_outputs/regression_diagnostics.png)

## Reproduce the analysis

The source CSV contains street addresses and is excluded from this repository. To rerun the analysis, place your copy of `AptsForRentAustin.csv` beside `austin_rent_regression.py`. The model uses `price_per_area`, `bedrooms`, `bathrooms`, `zipcode` and the eight `has_` amenity columns. It does not use listing titles or street addresses.

Run these commands from the repository directory with Python 3.

```sh
python -m pip install numpy pandas matplotlib scipy statsmodels
python austin_rent_regression.py
```

The script prints the results and refreshes the three output CSVs, text summary and diagnostic figure in [exercise3_outputs](exercise3_outputs/).
