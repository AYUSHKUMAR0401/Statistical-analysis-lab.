from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import norm


# Load dataset
BASE_DIR = Path(__file__).resolve().parents[1]
df = pd.read_csv(BASE_DIR / "data" / "student-mat.csv", sep=";")

grades = df["G3"].to_numpy()

# Population statistics (empirical dataset)
population_mean = float(np.mean(grades))
population_std = np.std(grades, ddof=1)

# Sampling configuration
sample_size = 30
number_of_samples = 10000

# Generate repeated random samples
rng = np.random.default_rng(42)

samples = rng.choice(
    grades,
    size=(number_of_samples, sample_size),
    replace=True
)

# Calculate each sample mean
sample_means = samples.mean(axis=1)

# Calculate theoretical standard error
theoretical_se = population_std / np.sqrt(sample_size)

# Calculate observed standard error
empirical_se = np.std(sample_means, ddof=1)

print("========== SAMPLING DISTRIBUTION ==========")

print("Dataset Mean:", population_mean)
print("Dataset Standard Deviation:", population_std)

print("Number of Samples:", number_of_samples)
print("Sample Size:", sample_size)

print("Mean of Sample Means:", sample_means.mean())
print("Theoretical Standard Error:", theoretical_se)
print("Empirical Standard Error:", empirical_se)


# Plot sampling distribution
x = np.linspace(
    sample_means.min(),
    sample_means.max(),
    300
)

y = norm.pdf(
    x,
    loc=population_mean,
    scale=theoretical_se
)

plt.figure(figsize=(10, 5))

sns.histplot(
    sample_means,
    bins=40,
    stat="density",
    color="skyblue",
    edgecolor="black",
    label="Sampling Distribution"
)

plt.plot(
    x,
    y,
    color="red",
    linewidth=2,
    label="Theoretical Normal Curve"
)
plt.axvline(
    population_mean,
    color="green",
    linestyle="--",
    label="Dataset Mean"
)

plt.title("Sampling Distribution of Student Grade Means")
plt.xlabel("Sample Mean")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.show()

# ============================================================
# CENTRAL LIMIT THEOREM: SAMPLE SIZE COMPARISON
# ============================================================

sample_sizes = [5, 10, 30, 100]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for ax, n in zip(axes.flatten(), sample_sizes):

    samples = rng.choice(
        grades,
        size=(10000, n),
        replace=True
    )

    means = samples.mean(axis=1)

    theoretical_se = population_std / np.sqrt(n)

    x = np.linspace(means.min(), means.max(), 300)

    y = norm.pdf(
        x,
        loc=population_mean,
        scale=theoretical_se
    )

    sns.histplot(
        means,
        bins=40,
        stat="density",
        color="skyblue",
        edgecolor="black",
        ax=ax
    )

    ax.plot(x, y, color="red", linewidth=2)

    ax.set_title(f"Sample Size = {n}")
    ax.set_xlabel("Sample Mean")
    ax.set_ylabel("Density")

plt.suptitle("Central Limit Theorem: Effect of Sample Size")
plt.tight_layout()
plt.show()


# ============================================================
# MARKOV'S INEQUALITY
# ============================================================

print("\n========== MARKOV'S INEQUALITY ==========")

a = 15

# Theoretical upper bound
markov_bound = population_mean / a

# Actual observed probability
actual_probability = np.mean(grades >= a)

print("Threshold:", a)
print("Markov Upper Bound:", markov_bound)
print("Actual Probability:", actual_probability)

print(
    "Is Markov inequality satisfied?",
    actual_probability <= markov_bound
)

# ============================================================
# CHEBYSHEV'S INEQUALITY
# ============================================================

print("\n========== CHEBYSHEV'S INEQUALITY ==========")

k = 2

# Theoretical upper bound
chebyshev_bound = 1 / (k ** 2)

# Calculate the deviation threshold
deviation = k * population_std

# Actual probability outside the interval
actual_tail_probability = np.mean(
    np.abs(grades - population_mean) >= deviation
)

print("K:", k)
print("Mean:", population_mean)
print("Standard Deviation:", population_std)
print("Deviation Threshold:", deviation)

print("Chebyshev Upper Bound:", chebyshev_bound)
print("Actual Tail Probability:", actual_tail_probability)

print(
    "Is Chebyshev inequality satisfied?",
    actual_tail_probability <= chebyshev_bound
)