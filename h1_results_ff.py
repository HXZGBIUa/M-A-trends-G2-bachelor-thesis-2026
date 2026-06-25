import pandas as pd
from scipy import stats

df = pd.read_csv("car_ff.csv")

print("H1 (Carhart 4-factor) - two-sided one-sample t-test vs 0\n")
for col, label in [("CAR_1_1_ff", "[-1,+1]"),
                   ("CAR_2_2_ff", "[-2,+2]"),
                   ("CAR_0_1_ff", "[0,+1]")]:
    s = df[col].dropna()
    t, p = stats.ttest_1samp(s, 0)
    print(f"{label}: n={len(s)}, mean={s.mean()*100:.2f}%, median={s.median()*100:.2f}%, "
          f"std={s.std()*100:.2f}%, %pos={(s > 0).mean()*100:.1f}%, t={t:.3f}, p={p:.3f}")
