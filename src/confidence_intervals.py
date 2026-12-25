import pandas as pd
import numpy as np
from scipy.stats import t , norm
from pathlib import Path

# Load dataset
BASE_DIR = Path(__file__).resolve().parents[1]
df = pd.read_csv(
    BASE_DIR / "data" / "student-mat.csv",
    sep=";"
)

grades = df["G3"]

# Sample statistics
n = len(grades)
sample_mean = grades.mean()
sample_std = grades.std(ddof=1)

# Confidence level
confidence_level = 0.95
alpha = 1 - confidence_level

# Degrees of freedom
dfree = n - 1

# Critical t-value
t_critical = t.ppf(1 - alpha / 2, dfree)

# Standard error
standard_error = sample_std / np.sqrt(n)

# Margin of error
margin_error = t_critical * standard_error

# Confidence interval
lower = sample_mean - margin_error
upper = sample_mean + margin_error

print("95% CONFIDENCE INTERVAL")
print("-----------------------")
print(f"Sample size: {n}")
print(f"Sample mean: {sample_mean:.4f}")
print(f"Sample standard deviation: {sample_std:.4f}")
print(f"Degrees of freedom: {dfree}")
print(f"Critical t-value: {t_critical:.4f}")
print(f"Standard error: {standard_error:.4f}")
print(f"Margin of error: {margin_error:.4f}")
print(f"Lower bound: {lower:.4f}")
print(f"Upper bound: {upper:.4f}")

confidence_levels = [0.90, 0.95, 0.99]

print("\nCONFIDENCE INTERVAL COMPARISON")
print("--------------------------------")

for confidence in confidence_levels:

    alpha = 1 - confidence

    critical_t = t.ppf(
        1 - alpha / 2,
        dfree
    )

    margin = critical_t * standard_error

    lower = sample_mean - margin
    upper = sample_mean + margin

    print(f"\nConfidence Level: {confidence * 100:.0f}%")
    print(f"Critical t-value: {critical_t:.4f}")
    print(f"Margin of Error: {margin:.4f}")
    print(f"Interval: ({lower:.4f}, {upper:.4f})")
    print(f"Width: {upper - lower:.4f}")


# Passing students
passed = (grades >= 10).sum()

# Sample proportion
p_hat = passed / n

# Confidence level
confidence = 0.95
alpha = 1 - confidence

# Critical Z-value
z_critical = norm.ppf(1 - alpha / 2)

# Standard error of proportion
se_proportion = np.sqrt(
    p_hat * (1 - p_hat) / n
)

# Margin of error
margin = z_critical * se_proportion

# Confidence interval
lower = p_hat - margin
upper = p_hat + margin

print("\n95% CONFIDENCE INTERVAL FOR PROPORTION")
print("--------------------------------------")
print(f"Passed students: {passed}")
print(f"Sample size: {n}")
print(f"Sample proportion: {p_hat:.4f}")
print(f"Standard error: {se_proportion:.4f}")
print(f"Margin of error: {margin:.4f}")
print(f"Lower bound: {lower:.4f}")
print(f"Upper bound: {upper:.4f}")