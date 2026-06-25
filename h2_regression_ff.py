import pandas as pd
import numpy as np
import statsmodels.api as sm

# 0. Load
df = pd.read_csv("regression_dataset_complete_ff.csv")
print(f"Dataset loaded: {len(df)} observations")

# 1. Variable setup (DV is the only change vs the market model)
DEPVAR = "CAR_1_1_ff_w"

CONTROLS = [
    "leverage_w",
    "log_assets",
    "tobin_q_w",
    "rel_size_w",
    "private_target",
    "stock_deal",
    "mixed_deal",
    "undisclosed_payment",
    "other_deal",
    "diversifying",
    "cross_border",
    "rd_intensity_w",
    "roa_w",
]

# Year fixed effects (2010 omitted as baseline)
year_dummies = pd.get_dummies(df["year"], prefix="yr", drop_first=True).astype(int)

VAR_LABELS = {
    "holder67":            "Holder67",
    "longholder":          "Longholder",
    "leverage_w":          "Leverage",
    "log_assets":          "Firm size",
    "tobin_q_w":           "Tobin's Q",
    "rel_size_w":          "Relative deal size",
    "private_target":      "Private target",
    "stock_deal":          "Stock deal",
    "mixed_deal":          "Mixed deal",
    "undisclosed_payment": "Undisclosed payment",
    "other_deal":          "Other deal",
    "diversifying":        "Diversifying",
    "cross_border":        "Cross-border",
    "rd_intensity_w":      "R&D intensity",
    "roa_w":               "ROA",
    "const":               "Constant",
}

# 2. Run regressions (identical specifications to the market model)
def run_ols(y, X_vars, data, year_fe=True):
    X = data[X_vars].copy()
    if year_fe:
        X = pd.concat([X, year_dummies], axis=1)
    X = sm.add_constant(X)
    return sm.OLS(data[y], X).fit(cov_type="HC3")

def run_ols_clustered(y, X_vars, data, year_fe=True):
    X = data[X_vars].copy()
    if year_fe:
        X = pd.concat([X, year_dummies], axis=1)
    X = sm.add_constant(X)
    return sm.OLS(data[y], X).fit(
        cov_type="cluster", cov_kwds={"groups": data["PERMNO"]}
    )

m1 = run_ols(DEPVAR, ["holder67"], df, year_fe=False)              # (1) bivariate
m2 = run_ols(DEPVAR, ["holder67"] + CONTROLS, df, year_fe=True)    # (2) main
m3 = run_ols(DEPVAR, ["longholder"] + CONTROLS, df, year_fe=True)  # (3) alt proxy
m4 = run_ols_clustered(DEPVAR, ["holder67"] + CONTROLS, df, year_fe=True)  # (4) clustered

MODELS      = [m1, m2, m3, m4]
MODEL_NAMES = ["(1)", "(2)", "(3)", "(4)"]

# 3. Console summary (year dummies suppressed)
for name, m in zip(MODEL_NAMES, MODELS):
    print(f"\n-- Model {name} --")
    for v in m.params.index:
        if v.startswith("yr"):
            continue
        coef, se, p = m.params[v], m.bse[v], m.pvalues[v]
        star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
        print(f"  {v:25s}  coef={coef:+.4f}  SE={se:.4f}  p={p:.3f}{star}")
    print(f"  N={int(m.nobs)}  R2={m.rsquared:.4f}  Adj R2={m.rsquared_adj:.4f}")

# 4. Save coefficients for the Step G comparison
def stars(p):
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.10: return "*"
    return ""

DISPLAY_VARS = ["holder67", "longholder"] + CONTROLS + ["const"]

def get_cell(model, var):
    if var not in model.params.index:
        return ("", "")
    coef, se, p = model.params[var], model.bse[var], model.pvalues[var]
    return (f"{coef*100:.3f}{stars(p)}", f"({se*100:.3f})")   # x100 for readability

rows = []
for var in DISPLAY_VARS:
    row = {"Variable": VAR_LABELS.get(var, var)}
    for mname, m in zip(MODEL_NAMES, MODELS):
        coef_str, se_str = get_cell(m, var)
        row[f"{mname} coef"] = coef_str
        row[f"{mname} SE"]   = se_str
    rows.append(row)

pd.DataFrame(rows).to_csv("h2_regression_ff.csv", index=False)
print("\nSaved: h2_regression_ff.csv")
