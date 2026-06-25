import pandas as pd
from scipy import stats

df = pd.read_csv('cars.csv')

for col, label in [('CAR_1_1','[-1,+1]'), ('CAR_2_2','[-2,+2]'), ('CAR_0_1','[0,+1]')]:
    t, p = stats.ttest_1samp(df[col].dropna(), 0)
    print(f"{label}: mean={df[col].mean()*100:.2f}%, median={df[col].median()*100:.2f}%, "
          f"std={df[col].std()*100:.2f}%, %pos={(df[col]>0).mean()*100:.1f}%, "
          f"t={t:.3f}, p={p:.3f}")
