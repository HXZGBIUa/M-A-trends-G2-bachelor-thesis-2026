import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

# ── Load loadings ─────────────────────────────────────────────────────────────
df = pd.read_csv("car_ff.csv")
load_cols = {
    "Market\n(MKT-RF)": "beta_mktrf",
    "Size\n(SMB)":      "beta_smb",
    "Value\n(HML)":     "beta_hml",
    "Momentum\n(UMD)":  "beta_umd",
}
loadings = {k: df[c].mean() for k, c in load_cols.items()}
# Standard error of the mean loading across deals
errors = {k: df[c].std(ddof=1) / np.sqrt(df[c].notna().sum()) for k, c in load_cols.items()}
print("Mean loadings (SE):")
for k in loadings:
    print(f"  {k.replace(chr(10), ' '):20s} {loadings[k]:+.3f}  (SE {errors[k]:.3f})")

# ── Style ─────────────────────────────────────────────────────────────────────
try:
    plt.rcParams["font.family"] = "Times New Roman"
except Exception:
    pass
plt.rcParams["font.size"] = 11

names  = list(loadings.keys())
values = list(loadings.values())
errs   = [errors[k] for k in names]

fig, ax = plt.subplots(figsize=(6.5, 4.0))

bar_colour = "#4C72B0"   # single muted blue
bars = ax.bar(names, values, color=bar_colour, width=0.62, zorder=3,
              yerr=errs, capsize=4,
              error_kw={"ecolor": "#333333", "elinewidth": 1.0, "capthick": 1.0})

# Zero baseline emphasised (HML and UMD sit near / below zero)
ax.axhline(0, color="black", linewidth=0.8, zorder=2)

# Value labels (offset to clear the error-bar caps)
for bar, v, e in zip(bars, values, errs):
    offset = e + 0.04 if v >= 0 else -(e + 0.07)
    ax.text(bar.get_x() + bar.get_width() / 2, v + offset,
            f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top",
            fontsize=10)

# Light horizontal gridlines only
ax.yaxis.grid(True, color="#DDDDDD", linewidth=0.7, zorder=0)
ax.set_axisbelow(True)

# Trim chartjunk
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_color("#888888")
ax.spines["bottom"].set_visible(False)

ax.set_ylabel("Mean factor loading")
ax.set_ylim(min(values) - 0.20, max(values) + 0.20)
ax.tick_params(axis="x", length=0)

plt.tight_layout()
plt.savefig("figure3_loadings_ff.png", dpi=300, bbox_inches="tight")