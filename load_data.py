
import pandas as pd
import joblib


import pandas as pd

# Load mathematics student records
df = pd.read_csv("student-mat.csv", sep=";")

# Display first five records
print(df.head())

# Display dataset size
print("Dataset shape:", df.shape)

# Calculate average final grade
print("Average final grade:", df["G3"].mean())

print("Average G1:",
      df["G1"]. mean())
print("Average G2:",
      df["G2"]. mean())

# Show dataset information
print("\nDataset Information:")
print(df.info())

# Show statistical summary
print("\nStatistical Summary:")
print(df.describe())

print("Column names:")
print(df.columns)

y = df["G3"]

print("Target variable:")
print(y.head())

X = df[["studytime", "absences", "G1", "G2"]]

print("Input features:")
print(X.head())

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

from sklearn.linear_model import LinearRegression

# Create the model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("Model trained successfully!")

# Predict final grades using testing data
predictions = model.predict(X_test)

print("First 5 predicted grades:")
print(predictions[:5])

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# Compare actual and predicted grades

comparison = pd.DataFrame({
    "Actual Grade": y_test.values,
    "Predicted Grade": predictions
})

print(comparison.head(10))

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

plt.scatter(y_test, predictions)

plt.xlabel("Actual Grades")
plt.ylabel("Predicted Grades")
plt.title("Actual vs Predicted Student Grades")

plt.show()

# Calculate correlation with final grades

correlations = df[
    ["studytime", "absences", "G1", "G2", "G3"]
].corr()

print("Correlation with final grade:")
print(correlations["G3"].sort_values(ascending=False))

correlations["G3"].drop("G3").sort_values().plot(
    kind="bar",
    title="Correlation of Features with Final Grade"
)

plt.xlabel("Student Features")
plt.ylabel("Correlation with G3")
plt.tight_layout()
plt.show()

from sklearn.tree import DecisionTreeRegressor

# Create Decision Tree model
tree_model = DecisionTreeRegressor(random_state=42)

# Train the model
tree_model.fit(X_train, y_train)

# Make predictions
tree_predictions = tree_model.predict(X_test)

print("Decision Tree predictions:")
print(tree_predictions[:5])

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Evaluate Decision Tree
tree_mae = mean_absolute_error(y_test, tree_predictions)
tree_mse = mean_squared_error(y_test, tree_predictions)
tree_r2 = r2_score(y_test, tree_predictions)

# Compare both models
results = pd.DataFrame({
    "Model": ["Linear Regression", "Decision Tree"],
    "MAE": [mae, tree_mae],
    "MSE": [mse, tree_mse],
    "R2 Score": [r2, tree_r2]
})

print("\nModel Comparison:")
print(results)

from sklearn.ensemble import RandomForestRegressor

# Create Random Forest model
forest_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train the model
forest_model.fit(X_train, y_train)

# Make predictions
forest_predictions = forest_model.predict(X_test)

print("Random Forest predictions:")
print(forest_predictions[:5])

# Evaluate Random Forest
forest_mae = mean_absolute_error(y_test, forest_predictions)
forest_mse = mean_squared_error(y_test, forest_predictions)
forest_r2 = r2_score(y_test, forest_predictions)

# Compare all three models
results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "MAE": [mae, tree_mae, forest_mae],
    "MSE": [mse, tree_mse, forest_mse],
    "R2 Score": [r2, tree_r2, forest_r2]
})

print("\nFinal Model Comparison:")
print(results)
import matplotlib.pyplot as plt

model_names = [
    "Linear Regression",
    "Decision Tree",
    "Random Forest"
]

mae_values = [mae, tree_mae, forest_mae]

plt.figure(figsize=(8, 5))

plt.bar(model_names, mae_values)

plt.xlabel("Machine Learning Models")
plt.ylabel("Mean Absolute Error")
plt.title("Comparison of Model Performance")
plt.tight_layout()
plt.show()

# Feature importance
importance = forest_model.feature_importances_
feature_names = X.columns
importance_df = pd.DataFrame({    
"Feature": feature_names,    
"Importance": importance
})
importance_df = importance_df.sort_values(    
by="Importance",    
ascending=False
)
print("\nFeature Importance:")
print(importance_df)
# Create graph
importance_df.plot(
    x="Feature",
    y="Importance",
    kind="bar",
    legend=False,
    title="Feature Importance in Random Forest"
)

plt.ylabel("Importance")
plt.tight_layout()
plt.show()

import joblib

# Save the trained model
joblib.dump(forest_model, "student_performance_model.pkl")

print("Model saved successfully!")
# Load the saved model
loaded_model = joblib.load("student_performance_model.pkl")

print("Model loaded successfully!")

# New student information
new_student = pd.DataFrame(
    [[3, 2, 12, 14]],
    columns=["studytime", "absences", "G1", "G2"]
)

# Predict final grade
prediction = loaded_model.predict(new_student)

print("Predicted final grade:", prediction[0])

# New student information
new_student = [[3, 2, 12, 14]]

# Predict final grade
prediction = loaded_model.predict(new_student)

print("Predicted final grade:", prediction[0])

loaded_model = joblib.load("student_performance_model.pkl")

# Experiment B: Predict without previous grades

X_new = df[["studytime", "absences"]]
y_new = df["G3"]

from sklearn.model_selection import train_test_split

X_train_new, X_test_new, y_train_new, y_test_new = train_test_split(
    X_new, y_new, test_size=0.2, random_state=42
)

print("Experiment B dataset prepared successfully!")
print("Training data:", X_train_new.shape)
print("Testing data:", X_test_new.shape)

from sklearn.linear_model import LinearRegression

# Create a new model
model_new = LinearRegression()

# Train the model
model_new.fit(X_train_new, y_train_new)

print("Experiment B model trained successfully!")

# Make predictions
predictions_new = model_new.predict(X_test_new)

print("First 5 predictions:")
print(predictions_new[:5])

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Calculate evaluation metrics
mae_new = mean_absolute_error(y_test_new, predictions_new)

mse_new = mean_squared_error(y_test_new, predictions_new)

r2_new = r2_score(y_test_new, predictions_new)

print("Experiment B Results")
print("MAE:", mae_new)
print("MSE:", mse_new)
print("R2 Score:", r2_new)

# Compare both experiments

comparison = pd.DataFrame({
    "Experiment": [
        "With Previous Grades",
        "Without Previous Grades"
    ],
    "MAE": [mae, mae_new],
    "MSE": [mse, mse_new],
    "R2 Score": [r2, r2_new]
})

print("\nExperiment Comparison:")
print(comparison)

import matplotlib.pyplot as plt

experiment_names = [
    "With Previous Grades",
    "Without Previous Grades"
]

mae_values = [mae, mae_new]

plt.figure(figsize=(8, 5))

plt.bar(experiment_names, mae_values)

plt.xlabel("Experiments")
plt.ylabel("Mean Absolute Error")
plt.title("Prediction Accuracy: Two Experiments")

plt.show()

# Save experiment comparison results

comparison.to_csv("experiment_results.csv", index=False)

print("Experiment results saved successfully!")

import joblib

# Save the trained Random Forest model
joblib.dump(forest_model, "student_performance_model.pkl")

print("Model saved successfully!")
