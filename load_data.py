
# =====================================================
# STUDENT PERFORMANCE PREDICTION USING MACHINE LEARNING
# =====================================================

# 1. Import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    KFold
)

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# 2. Load dataset

df = pd.read_csv("student-mat.csv", sep=";")

print("\nFIRST FIVE RECORDS:")
print(df.head())

print("\nDataset shape:", df.shape)

print("\nAverage final grade:", df["G3"].mean())
print("Average G1:", df["G1"].mean())
print("Average G2:", df["G2"].mean())


# 3. Explore dataset

print("\nDATASET INFORMATION:")
df.info()

print("\nSTATISTICAL SUMMARY:")
print(df.describe())

print("\nCOLUMN NAMES:")
print(df.columns.tolist())


# 4. Select features and target

X = df[["studytime", "absences", "G1", "G2"]]
y = df["G3"]

print("\nINPUT FEATURES:")
print(X.head())

print("\nTARGET VARIABLE:")
print(y.head())


# 5. Split dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# 6. Train Linear Regression model

linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

print("\nLinear Regression trained successfully!")


# 7. Train Decision Tree model

tree_model = DecisionTreeRegressor(
    random_state=42
)

tree_model.fit(X_train, y_train)

tree_predictions = tree_model.predict(X_test)

print("Decision Tree trained successfully!")


# 8. Train Random Forest model

forest_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

forest_model.fit(X_train, y_train)

forest_predictions = forest_model.predict(X_test)

print("Random Forest trained successfully!")


# 9. Evaluate all three models

model_predictions = {
    "Linear Regression": linear_predictions,
    "Decision Tree": tree_predictions,
    "Random Forest": forest_predictions
}

results_list = []

for model_name, predictions in model_predictions.items():

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    results_list.append({
        "Model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

results = pd.DataFrame(results_list)

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON - THREE MACHINE LEARNING MODELS")
print("=" * 65)

print(results.to_string(index=False))

print("=" * 65)

input("Press ENTER to continue...")


# 10. FIVE-FOLD CROSS-VALIDATION

print("\n" + "=" * 65)
print("FIVE-FOLD CROSS-VALIDATION RESULTS")
print("=" * 65)

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

cv_results = []

for name, model in models.items():

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="neg_mean_absolute_error"
    )

    cv_results.append({
        "Model": name,
        "Mean MAE": -scores.mean(),
        "Standard Deviation": scores.std()
    })

cv_table = pd.DataFrame(cv_results)

print("\nCROSS-VALIDATION COMPARISON:")
print(cv_table.to_string(index=False))

cv_table.to_csv(
    "cross_validation_results.csv",
    index=False
)

print("\nCross-validation results saved successfully!")

input("Press ENTER to continue...")


# 11. OVERFITTING CHECK

print("\n" + "=" * 65)
print("OVERFITTING CHECK")
print("=" * 65)

trained_models = {
    "Linear Regression": linear_model,
    "Decision Tree": tree_model,
    "Random Forest": forest_model
}

overfitting_results = []

for name, model in trained_models.items():

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_r2 = r2_score(y_train, train_predictions)
    test_r2 = r2_score(y_test, test_predictions)

    difference = train_r2 - test_r2

    overfitting_results.append({
        "Model": name,
        "Training R2": train_r2,
        "Testing R2": test_r2,
        "R2 Difference": difference
    })

    print("\nModel:", name)
    print("Training R2:", round(train_r2, 4))
    print("Testing R2:", round(test_r2, 4))
    print("R2 Difference:", round(difference, 4))

overfitting_table = pd.DataFrame(overfitting_results)

overfitting_table.to_csv(
    "overfitting_results.csv",
    index=False
)

print("\nOverfitting results saved successfully!")

print("\nOVERFITTING SUMMARY:")
print(overfitting_table.to_string(index=False))

input("Press ENTER to continue to the graphs...")


# 12. Compare actual and predicted grades

comparison = pd.DataFrame({
    "Actual Grade": y_test.values,
    "Predicted Grade": forest_predictions
})

print("\nACTUAL VS PREDICTED GRADES:")
print(comparison.head(10))


# 13. Plot actual vs predicted grades

plt.figure(figsize=(8, 5))

plt.scatter(y_test, forest_predictions)

plt.xlabel("Actual Grades")
plt.ylabel("Predicted Grades")
plt.title("Actual vs Predicted Student Grades")

plt.tight_layout()
plt.show()


# 14. Correlation analysis

correlations = df[
    ["studytime", "absences", "G1", "G2", "G3"]
].corr()

print("\nCORRELATION WITH FINAL GRADE:")

print(
    correlations["G3"].sort_values(
        ascending=False
    )
)

correlations["G3"].drop("G3").sort_values().plot(
    kind="bar",
    title="Correlation of Features with Final Grade"
)

plt.xlabel("Student Features")
plt.ylabel("Correlation with G3")

plt.tight_layout()
plt.show()


# 15. Compare model performance using MAE

plt.figure(figsize=(8, 5))

plt.bar(
    results["Model"],
    results["MAE"]
)

plt.xlabel("Machine Learning Models")
plt.ylabel("Mean Absolute Error")
plt.title("Comparison of Model Performance")

plt.tight_layout()
plt.show()


# 16. Feature importance using Random Forest

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": forest_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE:")
print(importance_df.to_string(index=False))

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


# 17. Save trained Random Forest model

joblib.dump(
    forest_model,
    "student_performance_model.pkl"
)

print("\nModel saved successfully!")


# 18. Load saved model

loaded_model = joblib.load(
    "student_performance_model.pkl"
)

print("Model loaded successfully!")


# 19. Predict grade for a new student

new_student = pd.DataFrame(
    [[3, 2, 12, 14]],
    columns=["studytime", "absences", "G1", "G2"]
)

prediction = loaded_model.predict(new_student)

print(
    "\nPredicted final grade:",
    prediction[0]
)


# =====================================================
# EXPERIMENT B: WITHOUT PREVIOUS GRADES
# =====================================================

# 20. Select only studytime and absences

X_new = df[["studytime", "absences"]]
y_new = df["G3"]


# 21. Split Experiment B dataset

X_train_new, X_test_new, y_train_new, y_test_new = (
    train_test_split(
        X_new,
        y_new,
        test_size=0.2,
        random_state=42
    )
)

print("\nExperiment B dataset prepared successfully!")

print("Training data:", X_train_new.shape)
print("Testing data:", X_test_new.shape)


# 22. Train Experiment B model

model_new = LinearRegression()

model_new.fit(
    X_train_new,
    y_train_new
)

print("Experiment B model trained successfully!")


# 23. Make predictions

predictions_new = model_new.predict(X_test_new)


# 24. Evaluate Experiment B

mae_new = mean_absolute_error(
    y_test_new,
    predictions_new
)

mse_new = mean_squared_error(
    y_test_new,
    predictions_new
)

rmse_new = np.sqrt(mse_new)

r2_new = r2_score(
    y_test_new,
    predictions_new
)

print("\nEXPERIMENT B RESULTS:")
print("MAE:", mae_new)
print("MSE:", mse_new)
print("RMSE:", rmse_new)
print("R2 Score:", r2_new)


# 25. Compare both experiments

experiment_comparison = pd.DataFrame({

    "Experiment": [
        "With Previous Grades",
        "Without Previous Grades"
    ],

    "MAE": [
        results.loc[
            results["Model"] == "Linear Regression",
            "MAE"
        ].iloc[0],
        mae_new
    ],

    "MSE": [
        results.loc[
            results["Model"] == "Linear Regression",
            "MSE"
        ].iloc[0],
        mse_new
    ],

    "RMSE": [
        results.loc[
            results["Model"] == "Linear Regression",
            "RMSE"
        ].iloc[0],
        rmse_new
    ],

    "R2 Score": [
        results.loc[
            results["Model"] == "Linear Regression",
            "R2 Score"
        ].iloc[0],
        r2_new
    ]

})

print("\nEXPERIMENT COMPARISON:")
print(experiment_comparison.to_string(index=False))


# 26. Plot experiment comparison

plt.figure(figsize=(8, 5))

plt.bar(
    experiment_comparison["Experiment"],
    experiment_comparison["MAE"]
)

plt.xlabel("Experiments")
plt.ylabel("Mean Absolute Error")
plt.title("Prediction Accuracy: Two Experiments")

plt.tight_layout()
plt.show()


# 27. Save experiment results

experiment_comparison.to_csv(
    "experiment_results.csv",
    index=False
)

print("\nExperiment results saved successfully!")

print("\n" + "=" * 65)
print("ALL PROJECT OPERATIONS COMPLETED SUCCESSFULLY!")
print("=" * 65)
