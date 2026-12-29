Statistical Analysis & Hypothesis Testing Laboratory

1. Project Overview

The Statistical Analysis & Hypothesis Testing Laboratory is an applied statistics project developed using Python. It explores student academic performance through statistical techniques, probability distributions, sampling theory, correlation, regression, hypothesis testing and confidence intervals.

The project uses the Student Performance Dataset from the UCI Machine Learning Repository, focusing on mathematics performance.

It combines statistical computation, data visualization and an interactive Streamlit dashboard to demonstrate how statistical methods can be applied to real-world datasets.

2. Problem Statement

Academic performance depends on several factors, including previous grades, study habits, attendance and personal circumstances.

Understanding these relationships requires more than calculating averages. Statistical techniques can help identify patterns, measure uncertainty, evaluate relationships and test hypotheses.

This project investigates student performance using mathematical and statistical methods.

3. Project Objectives

- Perform descriptive statistical analysis of academic grades.
- Understand and visualize probability distributions.
- Investigate sampling distributions and the Central Limit Theorem.
- Analyze relationships between academic variables.
- Build a simple linear regression model.
- Conduct statistical hypothesis tests.
- Estimate population parameters using confidence intervals.
- Present statistical results through an interactive dashboard.

4. Dataset Description

Dataset: Student Performance Dataset — Mathematics

Source: UCI Machine Learning Repository

Link: https://archive.ics.uci.edu/dataset/320/student+performance

Property| Description
Dataset size| 395 observations
Number of variables| 33
Domain| Education
Target variable| G3
Data format| CSV
Separator| Semicolon (;)

Important Variables

- G1: First-period grade.
- G2: Second-period grade.
- G3: Final grade.
- studytime: Weekly study-time category.
- absences: Number of school absences.
- sex: Student gender.

5. Methodology

The project follows six major statistical modules.

Module 1: Descriptive Statistics

Measures central tendency, dispersion and distribution shape.

Module 2: Probability Distributions

Implements normal, binomial and Poisson distributions.

Module 3: Sampling and CLT

Studies sampling distributions, standard error, Markov's inequality and Chebyshev's inequality.

Module 4: Correlation and Regression

Investigates statistical relationships and builds a simple linear regression model.

Module 5: Hypothesis Testing

Performs one-sample Z-test, one-sample t-test, Welch two-sample t-test and chi-square test of independence.

Module 6: Confidence Intervals

Estimates population means and proportions at different confidence levels.

6. Technology Stack

Technology| Purpose
Python| Core programming
NumPy| Numerical computations
Pandas| Data processing
SciPy| Statistical calculations
Statsmodels| Statistical analysis
Matplotlib| Visualization
Seaborn| Statistical visualization
Streamlit| Interactive dashboard
Git & GitHub| Version control

7. Project Architecture

The project separates statistical computations, data, visualizations and reporting.

- "data/": Stores the original dataset.
- "src/": Contains individual statistical implementation modules.
- "app.py": Runs the Streamlit dashboard.
- "reports/": Contains research documentation.
- "requirements.txt": Lists Python dependencies.
- "README.md": Provides project documentation.

8. Expected Outcomes

The project aims to demonstrate:

- Practical implementation of statistical theory.
- Interpretation of statistical results.
- Understanding of uncertainty and statistical significance.
- Application of mathematical concepts to real-world data.
- Development of an interactive data-analysis application.

9. Conclusion

This project provides an integrated implementation of fundamental statistical concepts using a real-world educational dataset. It demonstrates how descriptive and inferential statistics can be combined with Python programming and interactive visualization to investigate data systematically.