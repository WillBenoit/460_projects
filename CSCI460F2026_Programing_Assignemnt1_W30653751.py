######################################################
#  Student Name: Will Benoit
#  Course Code: CSCI 460 -- Fall 2026
#  Assignment Due Date: 10/25/26
#  GitHub Link: https://github.com/WillBenoit/460_projects/tree/main
######################################################

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
       accuracy_score,
       confusion_matrix,
       ConfusionMatrixDisplay,
       f1_score,
       classification_report,
   )
# Task I

# File uses semicolons so tell pandas with sep=";"
df = pd.read_csv("bank-full.csv", sep=";")

# Turn column into integers starting at 0 
df["job"] = df["job"].map({"admin.": 0, "blue-collar": 1, "entrepreneur": 2,
                           "housemaid": 3, "management": 4, "retired": 5,
                           "self-employed": 6, "services": 7, "student": 8,
                           "technician": 9, "unemployed": 10, "unknown": 11})
df["marital"] = df["marital"].map({"divorced": 0, "married": 1, "single": 2})
df["education"] = df["education"].map({"primary": 0, "secondary": 1,
                                       "tertiary": 2, "unknown": 3})
df["default"] = df["default"].map({"no": 0, "yes": 1})
df["housing"] = df["housing"].map({"no": 0, "yes": 1})
df["loan"] = df["loan"].map({"no": 0, "yes": 1})
df["contact"] = df["contact"].map({"cellular": 0, "telephone": 1, "unknown": 2})
df["month"] = df["month"].map({"apr": 0, "aug": 1, "dec": 2, "feb": 3,
                               "jan": 4, "jul": 5, "jun": 6, "mar": 7,
                               "may": 8, "nov": 9, "oct": 10, "sep": 11})
df["poutcome"] = df["poutcome"].map({"failure": 0, "other": 1,
                                     "success": 2, "unknown": 3})
df["y"] = df["y"].map({"no": 0, "yes": 1})

# Remove rows with NA
df = df.dropna()
print("Rows after removing missing values:", len(df))
print("Share of each class (0 = no, 1 = yes):")
print(df["y"].value_counts(normalize=True))

# X = every column except y
# y = column we want to predict
X = df.drop(columns=["y"])
y = df["y"]

# Task II

accuracy_list = []
f1_list = []

# Stratify = y keeps same yes/no propor in both parts
# random_state = trial gives different split each trial
for trial in range(1, 11):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.70, stratify=y, random_state=trial)

    model = GaussianNB()               
    model.fit(X_train, y_train)        
    y_pred = model.predict(X_test)     

    # Compare predicts with real answers
    accuracy = accuracy_score(y_pred, y_test)
    f1 = f1_score(y_pred, y_test, average="weighted")
    print("Trial", trial)
    print("The accuracy of my Naive Bayes Model is:", accuracy)
    print("The F1 Score of my Naive Bayes Model is:", f1)

    accuracy_list.append(accuracy)
    f1_list.append(f1)

# Table of 10 trials with mean and standard deviation
print("\nTask II results")
print("Trial  Accuracy      F1")
for i in range(10):
    print(f"{i + 1:5d}  {accuracy_list[i]:.4f}  {f1_list[i]:.4f}")
# ddof = 1 sample standard deviation
print(f"Accuracy: mean = {np.mean(accuracy_list):.4f}, std = {np.std(accuracy_list, ddof=1):.4f}")
print(f"F1-score: mean = {np.mean(f1_list):.4f}, std = {np.std(f1_list, ddof=1):.4f}")

# Task III

percentages = [10, 20, 30, 40, 50, 60, 70, 80, 90]
acc_means = []
acc_stds = []
f1_means = []
f1_stds = []

print("\nTask III results")
print("Train%  Test%  AccMean  AccStd  F1Mean   F1Std")

for pct in percentages:
    accs = []
    f1s = []
    
    # % for 10 trials
    for trial in range(1, 11):         
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, train_size=pct / 100, stratify=y, random_state=trial)
        model = GaussianNB()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accs.append(accuracy_score(y_pred, y_test))
        f1s.append(f1_score(y_pred, y_test, average="weighted"))

    acc_means.append(np.mean(accs))
    acc_stds.append(np.std(accs, ddof=1))
    f1_means.append(np.mean(f1s))
    f1_stds.append(np.std(f1s, ddof=1))
    print(f"{pct:6d}  {100 - pct:5d}  {acc_means[-1]:.4f}   {acc_stds[-1]:.4f}  "
          f"{f1_means[-1]:.4f}  {f1_stds[-1]:.4f}")

# Means vs training size
plt.errorbar(percentages, acc_means, yerr=acc_stds, marker="o", capsize=4, label="Accuracy")
plt.errorbar(percentages, f1_means, yerr=f1_stds, marker="s", capsize=4, label="Weighted F1-score")
plt.xlabel("Training data (%)")
plt.ylabel("Score (mean of 10 trials)")
plt.title("Gaussian Naive Bayes: performance vs. training size")
plt.legend()
plt.savefig("performance_vs_training_size.png")
