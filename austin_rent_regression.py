import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import shapiro
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from pathlib import Path


folder = Path(__file__).resolve().parent
output = folder / "exercise3_outputs"
output.mkdir(exist_ok=True)

data = pd.read_csv(folder / "AptsForRentAustin.csv", skipinitialspace=True)
data.columns = data.columns.str.strip()

amenities = [column for column in data.columns if column.startswith("has_")]
for column in amenities:
    data[column] = data[column].astype(str).str.strip().map({"True": 1, "False": 0})


y = data["price_per_area"]
X = data[["bedrooms", "bathrooms"] + amenities + ["zipcode"]]

X = pd.get_dummies(X, columns=["zipcode"], drop_first=True, dtype=float)
X = sm.add_constant(X.astype(float))


model = sm.OLS(y, X).fit()
residuals = model.resid
fitted = model.fittedvalues

print(model.summary())


# Normality: p >= 0.05 means normality is not rejected.
shapiro_stat, shapiro_p = shapiro(residuals)
jb_stat, jb_p, _, _ = jarque_bera(residuals)

dw = durbin_watson(residuals)

bp_stat, bp_p, bp_f, bp_f_p = het_breuschpagan(residuals, X, robust=True)

condition_number = model.condition_number

diagnostics = pd.DataFrame([
    ["R-squared", model.rsquared, np.nan, "At least 0.5"],
    ["Adjusted R-squared", model.rsquared_adj, np.nan, "Descriptive"],
    ["Overall F", model.fvalue, model.f_pvalue, "p < 0.05: some slope is nonzero"],
    ["Shapiro-Wilk", shapiro_stat, shapiro_p, "p >= 0.05: normality not rejected"],
    ["Jarque-Bera", jb_stat, jb_p, "p >= 0.05: normality not rejected"],
    ["Durbin-Watson", dw, np.nan, "1.5 to 2.5, in CSV row order"],
    ["Koenker Breusch-Pagan LM", bp_stat, bp_p, "p >= 0.05: constant variance not rejected"],
    ["Breusch-Pagan auxiliary F", bp_f, bp_f_p, "p >= 0.05: constant variance not rejected"],
    ["Condition number", condition_number, np.nan, "At most 1000"],
], columns=["test", "statistic", "p_value", "guideline"])

print("\nDiagnostic tests:")
print(diagnostics.to_string(index=False))

vif_values = []
for i in range(1, X.shape[1]):
    vif_values.append(variance_inflation_factor(X.values, i))
vif = pd.DataFrame({"term": X.columns[1:], "VIF": vif_values})

print("\nVariance inflation factors:")
print(vif.to_string(index=False))
print("\nDurbin-Watson uses CSV row order; no time order is supplied.")
if shapiro_p < 0.05 or bp_p < 0.05:
    print("Normality or constant variance is rejected; usual OLS inference needs caution.")

confidence = model.conf_int(alpha=0.05)
coefficients = pd.DataFrame({
    "coefficient": model.params,
    "standard_error": model.bse,
    "t_statistic": model.tvalues,
    "p_value": model.pvalues,
    "ci_95_lower": confidence[0],
    "ci_95_upper": confidence[1],
})
coefficients.to_csv(output / "coefficient_tests.csv", index_label="term")
diagnostics.to_csv(output / "diagnostic_tests.csv", index=False)
vif.to_csv(output / "variance_inflation_factors.csv", index=False)

summary = (
    model.summary().as_text()
    + "\n\nDiagnostic tests:\n" + diagnostics.to_string(index=False)
    + "\n\nVariance inflation factors:\n" + vif.to_string(index=False)
)
(output / "regression_summary.txt").write_text(summary, encoding="utf-8")


plt.rcParams.update({"font.size": 12, "axes.titlesize": 10})
fig, axes = plt.subplots(2, 2, figsize=(14, 7), layout="constrained")

axes[0, 0].scatter(fitted, residuals, alpha=0.6)
axes[0, 0].axhline(0, color="red", linestyle="--")
axes[0, 0].set_title("Residuals vs fitted values")
axes[0, 0].set_xlabel("Fitted price per square foot")
axes[0, 0].set_ylabel("Residual")

sm.qqplot(residuals, line="s", ax=axes[0, 1])
axes[0, 1].set_title("Normal Q-Q plot")

axes[1, 0].hist(residuals, bins=15, edgecolor="black")
axes[1, 0].set_title("Residual distribution")
axes[1, 0].set_xlabel("Residual")
axes[1, 0].set_ylabel("Number of listings")

axes[1, 1].plot(range(1, len(residuals) + 1), residuals)
axes[1, 1].axhline(0, color="red", linestyle="--")
axes[1, 1].set_title("Residuals in CSV order")
axes[1, 1].set_xlabel("CSV row order (not time)")
axes[1, 1].set_ylabel("Residual")

fig.savefig(output / "regression_diagnostics.png", dpi=300)
print(f"\nResults saved in: {output}")
plt.show()
plt.close(fig)
