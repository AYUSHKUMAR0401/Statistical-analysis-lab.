import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("C:\\Users\\user\\Desktop\\PROJECTS\\STATISTICAL ANALYSIS\\data\\student-mat.csv", sep=";")
grades = df["G3"]

mean = grades.mean()
median = grades.median()
#1. Histogram
plt.figure(figsize=(8,5))
sns.histplot(x=grades, bins=15, kde=True)

plt.title("Distribution of Final Grades")
plt.xlabel("Final Grades")
plt.ylabel("Frequency")
plt.show()

#2. Boxplot
plt.figure(figsize=(8,4))
sns.boxplot(x=grades)
plt.title("Student Grade Boxplot")
plt.show()

#3. mean vs median
plt.figure(figsize=(8,5))
plt.hist(grades, bins=15)
plt.axvline(mean, linestyle="--",
            label=f"Mean = {mean:.2f}", color='red')
plt.axvline(median, linestyle="--",
            label=f"Median = {median:.2f}", color='blue')

plt.legend()
plt.title("Mean vs Median")
plt.show()
