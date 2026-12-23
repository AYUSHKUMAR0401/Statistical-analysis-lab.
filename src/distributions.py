from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import norm, binom as binomial, poisson


# ============================================================
# 1. LOAD DATASET
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "student-mat.csv"

df = pd.read_csv(DATA_PATH, sep=";")

grades = df["G3"]
absences = df["absences"]

sns.set_theme(style="whitegrid")


# ============================================================
# 2. NORMAL DISTRIBUTION
# ============================================================

print("\n========== NORMAL DISTRIBUTION ==========")

# Calculate mean and standard deviation
mu = grades.mean()
sigma = grades.std(ddof=1)

# Generate x values
x = np.linspace(0, 20, 300)

# Theoretical normal probability density
normal_pdf = norm.pdf(x, loc=mu, scale=sigma)

print("Mean:", mu)
print("Standard Deviation:", sigma)

# Plot actual data and theoretical normal curve
plt.figure(figsize=(9, 5))

sns.histplot(
    x=grades,
    bins=np.arange(-0.5, 21.5, 1),
    stat="density",
    color="skyblue",
    alpha=0.6,
    edgecolor="black",
    label="Observed Grades"
)

plt.plot(
    x,
    normal_pdf,
    color="red",
    linewidth=2,
    label="Theoretical Normal Distribution"
)

plt.axvline(mu, color="green", linestyle="--", label="Mean")

plt.title("Normal Distribution of Student Final Grades")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# 3. BINOMIAL DISTRIBUTION
# ============================================================

print("\n========== BINOMIAL DISTRIBUTION ==========")

# Success = student passes (G3 >= 10)
p = float((grades >= 10).mean())

# Number of trials
n = 10

# Possible number of successes
k = np.arange(0, n + 1)

# Calculate binomial probabilities
binomial_probabilities = binomial.pmf(k, n, p)

print("Passing Probability:", p)
print("Number of Trials:", n)

# Probability of exactly 6 successes
probability_6 = binomial.pmf(6, n, p)

print("P(X = 6):", probability_6)

# Theoretical mean and variance
binomial_mean = n * p
binomial_variance = n * p * (1 - p)

print("Expected Number of Passes:", binomial_mean)
print("Theoretical Variance:", binomial_variance)

# Plot binomial distribution
plt.figure(figsize=(9, 5))

plt.bar(
    k,
    binomial_probabilities,
    color="orange",
    edgecolor="black",
    width=0.7,
    label="Binomial Probability"
)

plt.title("Binomial Distribution: Number of Passes in 10 Trials")
plt.xlabel("Number of Successful Students")
plt.ylabel("Probability")
plt.xticks(k)
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# 4. POISSON DISTRIBUTION
# ============================================================

print("\n========== POISSON DISTRIBUTION ==========")

# Average number of absences
lam = absences.mean()

# Possible absence counts for plotting
k_poisson = np.arange(0, int(absences.max()) + 1)

# Calculate Poisson probabilities
poisson_probabilities = poisson.pmf(k_poisson, mu=lam)

print("Average Absences (Lambda):", lam)

# Probability of exactly 5 absences
probability_5 = poisson.pmf(5, mu=lam)

print("P(X = 5):", probability_5)

# Actual mean and variance
actual_mean = absences.mean()
actual_variance = absences.var(ddof=1)

# Dispersion ratio
dispersion_ratio = actual_variance / actual_mean

print("Actual Mean:", actual_mean)
print("Actual Variance:", actual_variance)
print("Variance-to-Mean Ratio:", dispersion_ratio)

# Plot Poisson distribution
plt.figure(figsize=(10, 5))

plt.bar(
    k_poisson,
    poisson_probabilities,
    color="mediumseagreen",
    edgecolor="black",
    width=0.7,
    label="Theoretical Poisson Probability"
)

plt.title("Poisson Distribution of Student Absences")
plt.xlabel("Number of Absences")
plt.ylabel("Probability")
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# 5. FINAL SUMMARY
# ============================================================

print("\n========== DISTRIBUTION SUMMARY ==========")

print("\nNORMAL DISTRIBUTION")
print("Mean:", mu)
print("Standard Deviation:", sigma)

print("\nBINOMIAL DISTRIBUTION")
print("P(X = 6):", probability_6)
print("Theoretical Mean:", binomial_mean)
print("Theoretical Variance:", binomial_variance)

print("\nPOISSON DISTRIBUTION")
print("Lambda:", lam)
print("P(X = 5):", probability_5)
print("Actual Variance:", actual_variance)
print("Variance-to-Mean Ratio:", dispersion_ratio)