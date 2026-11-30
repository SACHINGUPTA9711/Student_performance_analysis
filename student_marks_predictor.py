# Student Marks Predictor
# Programming in Python - Course Project
# Idea: predict a student's final marks from study hours, attendance
# and previous marks using Linear Regression.

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ---------- Step 1: Read the data ----------
data = pd.read_csv("students.csv")
print("First 5 rows of data:")
print(data.head())
print("\nTotal rows and columns:", data.shape)

# ---------- Step 2: Look at the data ----------
print("\nMissing values:")
print(data.isnull().sum())

print("\nBasic statistics:")
print(data.describe())

print("\nAverage final marks:", data["final_marks"].mean())
print("Highest marks:", data["final_marks"].max())
print("Lowest marks:", data["final_marks"].min())

print("\nCorrelation with final marks:")
print(data.corr()["final_marks"])

# ---------- Step 3: Draw graphs ----------
# Graph 1: study hours vs marks
plt.scatter(data["study_hours"], data["final_marks"])
plt.title("Study Hours vs Final Marks")
plt.xlabel("Study Hours per day")
plt.ylabel("Final Marks")
plt.savefig("graph1_study_vs_marks.png")
plt.show()

# Graph 2: attendance vs marks
plt.scatter(data["attendance"], data["final_marks"], color="green")
plt.title("Attendance vs Final Marks")
plt.xlabel("Attendance (%)")
plt.ylabel("Final Marks")
plt.savefig("graph2_attendance_vs_marks.png")
plt.show()

# Graph 3: histogram of marks
plt.hist(data["final_marks"], bins=8, color="orange", edgecolor="black")
plt.title("Distribution of Final Marks")
plt.xlabel("Final Marks")
plt.ylabel("Number of Students")
plt.savefig("graph3_marks_histogram.png")
plt.show()

# ---------- Step 4: Build the model ----------
X = data[["study_hours", "attendance", "previous_marks"]]   # inputs
y = data["final_marks"]                                      # output

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

model = LinearRegression()
model.fit(X_train, y_train)

predicted = model.predict(X_test)
score = r2_score(y_test, predicted)
print("\nModel accuracy (R2 score):", round(score, 2))

# ---------- Step 5: Predict for a new student ----------
print("\n--- Predict marks for a new student ---")
hours = float(input("Enter study hours per day: "))
attend = float(input("Enter attendance percentage: "))
prev = float(input("Enter previous marks: "))

new_student = pd.DataFrame([[hours, attend, prev]],
                           columns=["study_hours", "attendance", "previous_marks"])
result = model.predict(new_student)[0]

if result > 100:
    result = 100
if result < 0:
    result = 0

print("Predicted final marks:", round(result, 1))

if result >= 75:
    print("Grade: A - Excellent!")
elif result >= 60:
    print("Grade: B - Good")
elif result >= 40:
    print("Grade: C - Average, study more")
else:
    print("Grade: F - Needs a lot of improvement")
