import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#load dataset
df = pd.read_csv("C:\\Users\\user\\Desktop\\PROJECTS\\STATISTICAL ANALYSIS\\data\\student-mat.csv" , sep = ";")
#select final grades
grades = df["G3"]

cv= (grades.std() / grades.mean()) * 100
print("Coefficient of Variation: ", cv)

#descriptive statisctics
print("Mean: ", grades.mean())
print("Median: ", grades.median())
print("Standard deviation: ", grades.std())
print("Variance: ", grades.var())
print("Mode: ", grades.mode())
print("Range: ", grades.max() - grades.min())
print("Skewness: ", grades.skew())
print("Kurtosis: ", grades.kurtosis())