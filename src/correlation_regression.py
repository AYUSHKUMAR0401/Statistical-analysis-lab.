import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import pearsonr , spearmanr , linregress
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
df = pd.read_csv(BASE_DIR / "data" / "student-mat.csv", sep=";")

x = df["G1"]
y = df["G3"]
# PEARSON CORRELATION AND COVARIANCE 
covariance = np.cov(x, y, ddof = 1)[0,1]
correlation , p_value = pearsonr(x, y)
print("COVARIANCE AND PEARSON CORRELATION")
print("="*50)
print(f"covariance between g1 and g3: {covariance:.4f}")
print(f"pearson correlation : {correlation:.4f}")
print(f"p-value: {p_value:.6f}")

# SPEARMAN CORRELATION
spearman_corr, spearman_p = spearmanr(x, y)
print("\nSPEARMAN CORRELATION")
print("="*50)
print(f"spearman correlation : {spearman_corr:.4f}")
print(f"p-value: {spearman_p:.10e}")

# Scatter plot with regression line
plt.figure(figsize=(8, 5))

sns.regplot(
    x=x,
    y=y,
    scatter_kws={"alpha": 0.5},
    line_kws={"color": "red"}
)

plt.title("First Period Grade vs Final Grade")
plt.xlabel("First Period Grade (G1)")
plt.ylabel("Final Grade (G3)")
plt.grid(alpha=0.3)
plt.show()

# Correlation heatmap
correlation_matrix = df[
    ["G1", "G2", "G3", "studytime", "absences"]
].corr(method="pearson")

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Pearson Correlation Heatmap")
plt.show()


# Simple Linear Regression
regression = linregress(x, y)

slope = regression.slope
intercept = regression.intercept
r_value = regression.rvalue
r_squared = r_value ** 2
regression_p = regression.pvalue

# Predictions
predicted_grades = intercept + slope * x

print("\nSIMPLE LINEAR REGRESSION")
print("="*50)
print(f"Slope: {slope:.4f}")
print(f"Intercept: {intercept:.4f}")
print(f"R-squared: {r_squared:.4f}")
print(f"Regression p-value: {regression_p:.10e}")

print("\nRegression Equation:")
print(f"G3 = {intercept:.4f} + {slope:.4f} * G1")

# Example prediction
example_g1 = 15
predicted_g3 = intercept + slope * example_g1

print(f"\nPredicted G3 for G1 = {example_g1}: {predicted_g3:.2f}")

# Calculate residuals
residuals = y - predicted_grades

print("\nREGRESSION DIAGNOSTICS")
print("="*50)

print(f"Mean residual: {residuals.mean():.4f}")
print(f"Residual standard deviation: {residuals.std():.4f}")
print(f"Mean absolute error: {np.mean(np.abs(residuals)):.4f}")
print(f"Root mean squared error: {np.sqrt(np.mean(residuals ** 2)):.4f}")

# Residual plot
plt.figure(figsize=(8, 5))

plt.scatter(predicted_grades, residuals, alpha=0.5)
plt.axhline(y=0, linestyle="--")

plt.xlabel("Predicted G3")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.grid(alpha=0.3)
plt.show()