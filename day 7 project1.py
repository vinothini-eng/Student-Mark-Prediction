
# DAY 7 - STUDENT MARKS PREDICTION
# Linear Regression

# Step 1: Import Libraries

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Step 2: Create Dataset

data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8],
    "marks": [32, 38, 45, 52, 60, 66, 74, 81]
}

df = pd.DataFrame(data)

print("\n--- ORIGINAL DATASET ---")
print(df)

# Step 3: Inspect Dataset

print("\n--- FIRST FIVE ROWS ---")
print(df.head())

print("\n--- DATASET INFORMATION ---")
print(df.info())

print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())

# Step 4: Clean Dataset

df = df.drop_duplicates()

df = df.dropna()

df = df[
    (df["study_hours"] >= 0) &
    (df["marks"] >= 0) &
    (df["marks"] <= 100)
]

print("\n--- CLEANED DATASET ---")
print(df)

# Step 5: Separate Input and Output

X = df[["study_hours"]]
y = df["marks"]

print("\nInput X:")
print(X)

print("\nOutput y:")
print(y)

# Step 6: Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

print("\nTraining Data:", len(X_train))
print("Testing Data:", len(X_test))

# Step 7: Create and Train Model

model = LinearRegression()

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

print("Coefficient:", model.coef_[0])
print("Intercept:", model.intercept_)

# Step 8: Predict Test Data

y_pred = model.predict(X_test)

print("\n--- ACTUAL VS PREDICTED MARKS ---")

for actual, predicted in zip(y_test, y_pred):
    print("Actual:", actual,
          "Predicted:", round(predicted, 2))

# Step 9: Evaluate Model

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("\n--- MODEL EVALUATION ---")

print("Mean Absolute Error:", round(mae, 2))
print("Mean Squared Error:", round(mse, 2))
print("R2 Score:", round(r2, 2))

# Step 10: Predict New Student Marks

new_student = pd.DataFrame({
    "study_hours": [9]
})

prediction = model.predict(new_student)

print("\n--- NEW STUDENT PREDICTION ---")

print("Study Hours: 9")
print("Predicted Marks:", round(prediction[0], 2))

# Step 11: Visualize Results

plt.scatter(
    X,
    y,
    color="blue",
    label="Actual Marks"
)

plt.plot(
    X,
    model.predict(X),
    color="red",
    label="Regression Line"
)

plt.xlabel("Study Hours")
plt.ylabel("Exam Marks")

plt.title("Student Marks Prediction")

plt.legend()
plt.grid(True)

plt.show()

print("\nProject Completed Successfully!")
