"""
outlier_robustness_updated.py
Robustness check 6.3: sensitivity to outlier treatment.

Inputs required in the same folder:
    cars.csv
    regression_dataset_rd.csv

"""

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm


def winsorize(series: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    """Clip a numeric series at lower/upper quantiles."""
    lo = series.quantile(lower)
    hi = series.quantile(upper)
    return series.clip(lo, hi)


def h1_stats(series: pd.Series) -> dict:
    """Summary statistics and tests for one CAR series."""
    s = series.dropna()
    t_stat, p_value = stats.ttest_1samp(s, 0)
    try:
        w_stat, w_p_value = stats.wilcoxon(s)
    except ValueError:
        w_stat, w_p_value = np.nan, np.nan
    return {
        "N": len(s),
        "Mean CAR": s.mean() * 100,
        "Median CAR": s.median() * 100,
        "Std. dev.": s.std(ddof=1) * 100,
        "% Positive": (s > 0).mean() * 100,
        "t-statistic": t_stat,
        "p-value": p_value,
        "Wilcoxon p-value": w_p_value,
    }


def make_year_dummies(data: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(data["year"].astype(int), prefix="yr", drop_first=True).astype(int)


def run_ols(data: pd.DataFrame, depvar: str, proxy: str, controls: list[str]):
    """OLS with year fixed effects and HC3 robust standard errors."""
    needed = [depvar, proxy, "year"] + controls
    clean = data.dropna(subset=needed).copy()
    y = clean[depvar].astype(float)
    X = clean[[proxy] + controls].astype(float)
    X = pd.concat([X, make_year_dummies(clean)], axis=1)
    X = sm.add_constant(X)
    return sm.OLS(y, X).fit(cov_type="HC3"), clean.index


def extract_model_row(model, specification: str, proxy: str) -> dict:
    proxy_name = "Holder67" if proxy.lower() == "holder67" else "Longholder"
    return {
        "Specification": specification,
        "Proxy": proxy_name,
        "N": int(model.nobs),
        "Coefficient": model.params[proxy] * 100,
        "Std. error": model.bse[proxy] * 100,
        "p-value": model.pvalues[proxy],
        "R-squared": model.rsquared,
        "Adjusted R-squared": model.rsquared_adj,
    }


# Load data
cars = pd.read_csv("cars.csv")
df = pd.read_csv("regression_dataset_rd.csv")

# Harmonize proxy names in case the input file uses lowercase names.
if "Holder67" not in df.columns and "holder67" in df.columns:
    df["Holder67"] = df["holder67"]
if "Longholder" not in df.columns and "longholder" in df.columns:
    df["Longholder"] = df["longholder"]

print("Loaded cars.csv:", cars.shape)
print("Loaded regression_dataset_rd.csv:", df.shape)

if len(cars) != 406:
    print("WARNING: cars.csv does not have 406 rows. Check that you are using the final file.")
if len(df) != 238:
    print("WARNING: regression_dataset_rd.csv does not have 238 rows. Check that you are using the final file.")

# H1: raw vs winsorized CARs
windows = {
    "[-1,+1]": "CAR_1_1",
    "[-2,+2]": "CAR_2_2",
    "[0,+1]": "CAR_0_1",
}

h1_rows = []
for label, col in windows.items():
    cars[col + "_w"] = winsorize(cars[col])

    raw = h1_stats(cars[col])
    raw.update({"Event window": label, "Specification": "Raw"})
    h1_rows.append(raw)

    win = h1_stats(cars[col + "_w"])
    win.update({"Event window": label, "Specification": "Winsorized 1%/99%"})
    h1_rows.append(win)

h1_table = pd.DataFrame(h1_rows)[[
    "Event window", "Specification", "N", "Mean CAR", "Median CAR", "Std. dev.",
    "% Positive", "t-statistic", "p-value", "Wilcoxon p-value"
]]

h1_table.to_csv("h1_outlier_robustness_updated.csv", index=False)
h1_table.to_excel("h1_outlier_robustness_updated.xlsx", index=False)

# H2: raw variables and Cook's distance
# IMPORTANT: ROA is included here, so the baseline winsorized models match Table 6.
controls_w = [
    "leverage_w", "log_assets", "tobin_q_w", "rel_size_w",
    "private_target", "stock_deal", "mixed_deal", "undisclosed_payment",
    "other_deal", "diversifying", "cross_border",
    "rd_intensity_w", "roa_w",
]

controls_raw = [
    "leverage", "log_assets", "tobin_q", "rel_size",
    "private_target", "stock_deal", "mixed_deal", "undisclosed_payment",
    "other_deal", "diversifying", "cross_border",
    "rd_intensity", "roa",
]

# Baseline winsorized models
m_base_holder, idx_base_holder = run_ols(df, "CAR_1_1_w", "Holder67", controls_w)
m_base_long, idx_base_long = run_ols(df, "CAR_1_1_w", "Longholder", controls_w)

# Raw-data models
m_raw_holder, idx_raw_holder = run_ols(df, "CAR_1_1", "Holder67", controls_raw)
m_raw_long, idx_raw_long = run_ols(df, "CAR_1_1", "Longholder", controls_raw)

# Cook's distance from baseline Holder67 model, using the same baseline controls.
# To keep Cook's distance aligned with rows, use the exact complete-case subset.
df_base = df.loc[idx_base_holder].copy()
influence = m_base_holder.get_influence()
cooks_d = influence.cooks_distance[0]
threshold = 4 / len(df_base)

df_cook = df_base.copy()
df_cook["cooks_distance"] = cooks_d
df_cook["influential"] = df_cook["cooks_distance"] > threshold

influential = df_cook[df_cook["influential"]].copy()
non_influential = df_cook[~df_cook["influential"]].copy()

# Cook exclusion models: same exclusion set for both proxies.
m_cook_holder, _ = run_ols(non_influential, "CAR_1_1_w", "Holder67", controls_w)
m_cook_long, _ = run_ols(non_influential, "CAR_1_1_w", "Longholder", controls_w)

h2_rows = [
    extract_model_row(m_base_holder, "Baseline winsorized", "Holder67"),
    extract_model_row(m_raw_holder, "Raw data", "Holder67"),
    extract_model_row(m_cook_holder, "Cook's distance exclusion", "Holder67"),
    extract_model_row(m_base_long, "Baseline winsorized", "Longholder"),
    extract_model_row(m_raw_long, "Raw data", "Longholder"),
    extract_model_row(m_cook_long, "Cook's distance exclusion", "Longholder"),
]

h2_table = pd.DataFrame(h2_rows)
h2_table.to_csv("h2_outlier_robustness_updated.csv", index=False)
h2_table.to_excel("h2_outlier_robustness_updated.xlsx", index=False)

cook_summary = pd.DataFrame([{
    "H2 sample size": len(df_base),
    "Cook's distance threshold 4/N": threshold,
    "Number of influential observations": int(df_cook["influential"].sum()),
    "Sample size after exclusion": int((~df_cook["influential"]).sum()),
    "Maximum Cook's distance": df_cook["cooks_distance"].max(),
}])
cook_summary.to_csv("cook_summary_updated.csv", index=False)

cols_for_cook_file = [
    "Deal ID", "Company Name (Buyer/Investor)", "Company Name (Target/Issuer)",
    "Announcement Date", "CAR_1_1", "CAR_1_1_w", "Holder67", "Longholder",
    "rel_size", "rel_size_w", "cooks_distance"
]
existing_cols = [c for c in cols_for_cook_file if c in influential.columns]
cook_table = influential[existing_cols].sort_values("cooks_distance", ascending=False)
cook_table.to_csv("cook_influential_observations_updated.csv", index=False)
cook_table.to_excel("cook_influential_observations_updated.xlsx", index=False)

print("\nH1 outlier robustness table:")
print(h1_table.round(4).to_string(index=False))

print("\nCook's distance summary:")
print(cook_summary.round(4).to_string(index=False))

print("\nH2 outlier robustness table:")
print(h2_table.round(4).to_string(index=False))

print("\nFiles created:")
for file in [
    "h1_outlier_robustness_updated.csv",
    "h1_outlier_robustness_updated.xlsx",
    "h2_outlier_robustness_updated.csv",
    "h2_outlier_robustness_updated.xlsx",
    "cook_summary_updated.csv",
    "cook_influential_observations_updated.csv",
    "cook_influential_observations_updated.xlsx",
]:
    print("-", file)
