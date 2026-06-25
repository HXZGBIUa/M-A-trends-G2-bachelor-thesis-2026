import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy import stats

# ── APA7 style settings ───────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "DejaVu Serif"],
    "font.size":          11,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.linewidth":     0.8,
    "axes.edgecolor":     "black",
    "xtick.direction":    "out",
    "ytick.direction":    "out",
    "xtick.major.size":   4,
    "ytick.major.size":   4,
    "figure.dpi":         300,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.facecolor":  "white",
})

# ── Load data ─────────────────────────────────────────────────────────────────
cars = pd.read_csv("cars.csv")
df   = pd.read_csv("regression_dataset_complete.csv")

print("Loaded data.")
print(f"  cars.csv:                    {len(cars)} deals")
print(f"  regression_dataset_complete: {len(df)} deals")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1: CAR [-1,+1] distribution
# ─────────────────────────────────────────────────────────────────────────────

car = cars["CAR_1_1"].dropna() * 100   # convert to %
n   = len(car)
mean_car = car.mean()
t_stat, p_val = stats.ttest_1samp(car, 0)

fig1, ax1 = plt.subplots(figsize=(6.5, 4.0))

# Histogram
counts, bins, patches = ax1.hist(
    car,
    bins=40,
    color="#4472C4",
    edgecolor="white",
    linewidth=0.4,
    alpha=0.85,
    zorder=2,
)

# Normal distribution overlay
x = np.linspace(car.min(), car.max(), 300)
y = stats.norm.pdf(x, car.mean(), car.std())
y_scaled = y * (len(car) * (bins[1] - bins[0]))
ax1.plot(x, y_scaled, color="black", linewidth=1.2,
         linestyle="--", label="Normal distribution", zorder=3)

# Zero line
ax1.axvline(0, color="black", linewidth=0.8, linestyle="-", zorder=3)

# Mean line
ax1.axvline(mean_car, color="#C00000", linewidth=1.0,
            linestyle="--", zorder=3,
            label=f"Mean = {mean_car:.3f}%")

# Labels
ax1.set_xlabel("CAR [−1,+1] (%)", labelpad=6)
ax1.set_ylabel("Frequency", labelpad=6)
ax1.legend(frameon=False, fontsize=9)

# Stats annotation
stats_text = (
    f"N = {n}\n"
    f"Mean = {mean_car:.3f}%\n"
    f"Median = {car.median():.3f}%\n"
    f"Std = {car.std():.3f}%\n"
    f"t = {t_stat:.3f}, p = {p_val:.3f}"
)
ax1.text(0.97, 0.97, stats_text,
         transform=ax1.transAxes,
         fontsize=8,
         verticalalignment="top",
         horizontalalignment="right",
         bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                   edgecolor="lightgrey", linewidth=0.5))

# Figure caption below (APA7 style)
fig1.text(0.0, -0.06,
          "Figure 1\n"
          "Distribution of Cumulative Abnormal Returns Around AI Acquisition Announcements\n"
          "Note. Distribution of CARs over the [−1,+1] event window for 406 AI acquisition "
          "announcements\n(January 2010 – December 2024). CARs estimated using the market model "
          "with estimation window\n[−250, −11]. The dashed black curve shows the theoretical "
          "normal distribution. The vertical solid\nline marks zero; the dashed red line marks "
          "the sample mean.",
          fontsize=8,
          verticalalignment="top",
          style="normal",
          wrap=True)

plt.tight_layout()
fig1.savefig("figure1_car_distribution.png", dpi=300, bbox_inches="tight")
print("✓  Saved: figure1_car_distribution.png")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2: Deal frequency by year (full 406 sample)
# ─────────────────────────────────────────────────────────────────────────────

cars["year"] = pd.to_datetime(cars["Announcement Date"]).dt.year
year_counts  = cars["year"].value_counts().sort_index()

fig2, ax2 = plt.subplots(figsize=(6.5, 4.0))

bars = ax2.bar(
    year_counts.index,
    year_counts.values,
    color="#4472C4",
    edgecolor="white",
    linewidth=0.4,
    alpha=0.85,
    zorder=2,
    width=0.7,
)

# Post-ChatGPT shading
ax2.axvspan(2022.5, year_counts.index.max() + 0.5,
            color="#FFC000", alpha=0.12, zorder=1,
            label="Post-ChatGPT (Nov 2022–)")

# Annotation line at Nov 2022
ax2.axvline(2022.5, color="#FFC000", linewidth=1.0,
            linestyle="--", zorder=3)

ax2.text(2022.6, year_counts.max() * 0.95,
         "ChatGPT\nlaunched",
         fontsize=7.5, color="#7F6000",
         verticalalignment="top")

# Value labels on bars
for bar in bars:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2,
             h + 0.3, str(int(h)),
             ha="center", va="bottom", fontsize=7.5)

ax2.set_xlabel("Year", labelpad=6)
ax2.set_ylabel("Number of AI Acquisitions", labelpad=6)
ax2.set_xticks(year_counts.index)
ax2.set_xticklabels(year_counts.index, rotation=45, ha="right", fontsize=9)
ax2.set_ylim(0, year_counts.max() * 1.15)
ax2.legend(frameon=False, fontsize=9)
ax2.yaxis.set_major_locator(mtick.MaxNLocator(integer=True))

# Figure caption below
fig2.text(0.0, -0.10,
          "Figure 2\n"
          "Number of AI Acquisitions by Year (2010–2024)\n"
          "Note. Annual count of AI-related acquisitions by US-listed acquirers "
          "with valid CRSP return data\n(N = 406). Sample constructed from FactSet "
          "M&A Screener using keyword filters applied to target business\n"
          "descriptions, including: artificial intelligence, machine learning, deep "
          "learning, large language\nmodels, natural language processing, computer "
          "vision, and generative AI, among other related terms.\nThe shaded region "
          "indicates the post-ChatGPT period (November 2022 onwards).",
          fontsize=8,
          verticalalignment="top")

plt.tight_layout()
fig2.savefig("figure2_deal_frequency.png", dpi=300, bbox_inches="tight")
print("✓  Saved: figure2_deal_frequency.png")
plt.close()

