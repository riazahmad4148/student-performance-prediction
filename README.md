Student Performance Prediction Using Machine Learning

1. Project Overview

This project develops a machine learning system to predict students' final academic grades using historical student performance data.

The main objective is to investigate how machine learning algorithms can support academic performance prediction and identify which student-related features are most useful for making predictions.

2. Research Questions

Can machine learning predict students' final academic grades?

Which machine learning model performs best on this dataset?

How does prediction performance change when previous grades are excluded?

3. Dataset

Source: UCI Machine Learning Repository

Dataset: Student Performance Dataset

File used: student-mat.csv

The dataset contains information about students, including study time, absences and academic grades.

Dataset link: https://archive.ics.uci.edu/dataset/320/student+performance

Target variable: G3 (Final Grade)

4. Input Features

The first experiment uses:

Study time

Absences

G1 (First-period grade)

G2 (Second-period grade)

The second experiment excludes G1 and G2 to investigate prediction using other student information.

5. Machine Learning Algorithms

Three regression algorithms were implemented:

Linear Regression

Decision Tree Regressor

Random Forest Regressor

6. Evaluation Metrics

The models are evaluated using:

Mean Absolute Error (MAE)

Mean Squared Error (MSE)

R² Score

7. Experiments

Experiment A: Predicting final grades using previous academic grades and other selected features.

Experiment B: Predicting final grades without previous academic grades.

The experiments investigate how previous academic performance affects prediction accuracy.

8. Technologies Used

Python

Pandas

NumPy

Matplotlib

Scikit-learn

Joblib

Streamlit

Git and GitHub

9. Interactive Web Application

A Streamlit application was developed to allow users to:

Enter student information.

Predict final academic grades.

View predicted performance.

View prediction history.

Download prediction history as a CSV file.

10. How to Run the Project

Install the required libraries:

pip install -r requirements.txt

Run the application:

python -m streamlit run app.py

11. Research Limitations

The dataset represents students from Portuguese secondary schools.

Predictions are based on the available dataset and selected features.

Feature importance and correlation do not establish causation.

Model performance may differ on students from other educational systems.

12. Future Improvements

Evaluate additional machine learning algorithms.

Improve model performance through hyperparameter tuning.

Apply cross-validation.

Test the model on additional educational datasets.

Investigate early academic intervention applications.

13. Author

Riaz Ahmad

BS Computer Science

Project: Student Performance Prediction Using Machine Learning

## 14. Application Screenshot

![Student Performance Prediction Application](app_screenshot.png)