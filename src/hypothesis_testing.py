import pandas as pd
import numpy as np
from scipy.stats import norm , ttest_1samp , ttest_ind , chi2_contingency
from pathlib import Path

# Load dataset
BASE_DIR = Path(__file__).resolve().parents[1]
df = pd.read_csv(BASE_DIR / "data" / "student-mat.csv", sep=";")

grades = df["G3"]

# Sample statistics
sample_mean = grades.mean()
sigma = grades.std(ddof=0)
n = len(grades)

# Hypothesized population mean
mu_0 = 10

# Significance level
alpha = 0.05

# Z statistic
z_stat = (sample_mean - mu_0) / (sigma / np.sqrt(n))

# Two-tailed p-value
p_value = 2 * (1 - norm.cdf(abs(z_stat)))

print("ONE-SAMPLE Z-TEST")
print("-----------------")
print(f"Sample mean: {sample_mean:.4f}")
print(f"Reference standard deviation: {sigma:.4f}")
print(f"Sample size: {n}")
print(f"Z statistic: {z_stat:.4f}")
print(f"P-value: {p_value:.10f}")

if p_value < alpha:
    print("Decision: Reject H0")
else:
    print("Decision: Fail to reject H0")

# One-sample t-test
t_stat, t_p_value = ttest_1samp(grades, popmean=10)

print("\nONE-SAMPLE T-TEST")
print("-----------------")
print(f"T statistic: {t_stat:.4f}")
print(f"P-value: {t_p_value:.10f}")

if t_p_value < alpha:
    print("Decision: Reject H0")
else:
    print("Decision: Fail to reject H0")


# Divide students into two groups
group1 = df[df["studytime"] <= 2]["G3"]
group2 = df[df["studytime"] > 2]["G3"]

# Welch's independent two-sample t-test
t_stat, p_value = ttest_ind(
    group1,
    group2,
    equal_var=False
)

print("\nINDEPENDENT TWO-SAMPLE T-TEST")
print("-----------------------------")
print(f"Group 1 size: {len(group1)}")
print(f"Group 2 size: {len(group2)}")
print(f"Group 1 mean: {group1.mean():.4f}")
print(f"Group 2 mean: {group2.mean():.4f}")
print(f"T statistic: {t_stat:.4f}")
print(f"P-value: {p_value:.10f}")

if p_value < alpha:
    print("Decision: Reject H0")
else:
    print("Decision: Fail to reject H0")


# Create pass/fail category
df["result"] = np.where(df["G3"] >= 10, "Pass", "Fail")

# Contingency table
contingency_table = pd.crosstab(
    df["sex"],
    df["result"]
)

# Chi-square test
chi2_stat, p_value, dof, expected = chi2_contingency(
    contingency_table
)

print("\nCHI-SQUARE TEST OF INDEPENDENCE")
print("--------------------------------")
print(contingency_table)
print(f"Chi-square statistic: {chi2_stat:.4f}")
print(f"Degrees of freedom: {dof}")
print(f"P-value: {p_value:.10f}")

if p_value < alpha:
    print("Decision: Reject H0")
else:
    print("Decision: Fail to reject H0")