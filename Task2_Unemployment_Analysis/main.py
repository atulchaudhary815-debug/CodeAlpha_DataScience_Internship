"""Unemployment Analysis — CodeAlpha Task 2.
Replace data/unemployment_demo.csv with the official dataset before final submission.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "unemployment_demo.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# COLUMN_MAP: edit these names to match the official CodeAlpha dataset.
DATE_COL = "Date"
RATE_COL = "Estimated_Unemployment_Rate"
GROUP_COL = "Region"  # optional; set to None if unavailable

df = pd.read_csv(DATA)
required = [DATE_COL, RATE_COL]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns {missing}. Update DATE_COL/RATE_COL in main.py.")

df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce", dayfirst=True)
df[RATE_COL] = pd.to_numeric(df[RATE_COL].astype(str).str.replace("%", "", regex=False), errors="coerce")
df = df.dropna(subset=[DATE_COL, RATE_COL]).sort_values(DATE_COL)
if df.empty:
    raise ValueError("No valid rows after cleaning. Check the dataset date and unemployment-rate columns.")

print("Dataset shape:", df.shape)
print("\nMissing values after cleaning:\n", df.isna().sum())
print("\nDescriptive statistics:\n", df[RATE_COL].describe())

# Overall trend
monthly = df.groupby(df[DATE_COL].dt.to_period("M"))[RATE_COL].mean()
plt.figure(figsize=(12, 5))
monthly.index = monthly.index.to_timestamp()
plt.plot(monthly.index, monthly.values, linewidth=1.8)
plt.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-01-01"),
            color="orange", alpha=0.18, label="COVID-19 period (approx.)")
plt.title("Unemployment Rate Over Time")
plt.xlabel("Date")
plt.ylabel("Unemployment rate (%)")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "unemployment_trend.png", dpi=150)
plt.close()

# COVID period comparison; date window is explicitly stated.
pre = df.loc[df[DATE_COL] < "2020-03-01", RATE_COL]
cov = df.loc[(df[DATE_COL] >= "2020-03-01") & (df[DATE_COL] <= "2021-12-31"), RATE_COL]
post = df.loc[df[DATE_COL] >= "2022-01-01", RATE_COL]
comparison = pd.DataFrame({
    "Period": ["Before COVID (before Mar 2020)", "COVID window (Mar 2020–Dec 2021)", "After COVID window (from Jan 2022)"],
    "Average unemployment rate (%)": [pre.mean(), cov.mean(), post.mean()]
})
print("\nPeriod comparison:\n", comparison.to_string(index=False))
comparison.to_csv(OUT / "period_comparison.csv", index=False)

# Regional view, if a region column exists.
if GROUP_COL and GROUP_COL in df.columns:
    region_avg = df.groupby(GROUP_COL)[RATE_COL].mean().sort_values(ascending=False)
    region_avg.to_csv(OUT / "regional_average.csv")
    plt.figure(figsize=(10, max(4, 0.35 * len(region_avg))))
    sns.barplot(x=region_avg.values, y=region_avg.index)
    plt.xlabel("Average unemployment rate (%)")
    plt.ylabel("Region")
    plt.title("Average Unemployment Rate by Region")
    plt.tight_layout()
    plt.savefig(OUT / "regional_comparison.png", dpi=150)
    plt.close()

print(f"\nCharts and tables saved to: {OUT}")
print("Reminder: demo data is synthetic; rerun with the official dataset for valid findings.")
