import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("daily_aar_ff.csv")

try:
    plt.rcParams["font.family"] = "Times New Roman"
except Exception:
    pass
plt.rcParams["font.size"] = 11

fig, ax = plt.subplots(figsize=(7.0, 4.2))

tau    = df["tau"]
caar_m = df["caar_market"]   * 100
caar_c = df["caar_carhart"]  * 100
lo     = df["caar_ff_lo"]    * 100
hi     = df["caar_ff_hi"]    * 100

# 95% CI band on Carhart only
ax.fill_between(tau, lo, hi, color="#4C72B0", alpha=0.15,
                linewidth=0, zorder=1, label="95% confidence interval (Carhart)")

# Market reference line (clean, grey)
ax.plot(tau, caar_m, linewidth=1.5, color="#888888",
        label="Market model", zorder=3)
# Carhart line
ax.plot(tau, caar_c, marker="o", markersize=3.5, linewidth=1.7,
        color="#4C72B0", label="Carhart four-factor", zorder=4)

# Announcement day + zero baseline
ax.axvline(0, color="#BBBBBB", linewidth=0.8, linestyle="--", zorder=2)
ax.axhline(0, color="black", linewidth=0.8, zorder=2)

ax.yaxis.grid(True, color="#EEEEEE", linewidth=0.7, zorder=0)
ax.set_axisbelow(True)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.spines["left"].set_color("#888888")
ax.spines["bottom"].set_color("#888888")

ax.set_xlabel("Trading days relative to announcement")
ax.set_ylabel("Cumulative AAR (%)")
ax.set_xticks(list(tau))
ax.legend(frameon=False, loc="upper left", fontsize=10)

plt.tight_layout()
plt.savefig("figure4_caar_overlay_ff.png", dpi=300, bbox_inches="tight")
print("Saved: figure4_caar_overlay_ff.png")
