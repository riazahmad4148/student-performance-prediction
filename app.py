import streamlit as st
import pandas as pd
import joblib

# Page settings
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓"
)

# Load trained model
model = joblib.load("student_performance_model.pkl")

# Initialize prediction history
if "history" not in st.session_state:
    st.session_state.history = []

# Application title
st.title("🎓 Student Performance Prediction")

st.write(
    "Predict a student's final grade using Machine Learning."
)

# About the model
st.header("About the AI Model")
st.write("Model: Random Forest Regressor")
st.write("Dataset: UCI Student Performance Dataset")
st.write("Task: Predicting student final grades")

# Student information
st.header("Enter Student Information")

studytime = st.number_input(
    "Study Time Category (1–4)",
    min_value=1,
    max_value=4,
    value=3
)

absences = st.number_input(
    "Number of Absences",
    min_value=0,
    max_value=100,
    value=2
)

G1 = st.number_input(
    "First Period Grade",
    min_value=0,
    max_value=20,
    value=12
)

G2 = st.number_input(
    "Second Period Grade",
    min_value=0,
    max_value=20,
    value=14
)

# Prediction
if st.button("Predict Final Grade"):

    new_student = pd.DataFrame(
        [[studytime, absences, G1, G2]],
        columns=["studytime", "absences", "G1", "G2"]
    )

    prediction = model.predict(new_student)
    predicted_grade = float(prediction[0])

    # Save prediction history
    st.session_state.history.append({
        "Study Time": studytime,
        "Absences": absences,
        "G1": G1,
        "G2": G2,
        "Predicted Grade": round(predicted_grade, 2)
    })

    # Display result
    st.success(
        f"Predicted Final Grade: {predicted_grade:.2f} / 20"
    )

    # Pass or below pass mark
    if predicted_grade >= 10:
        st.write("Prediction: Pass")
    else:
        st.write("Prediction: Below pass mark")

    # Dashboard
    st.subheader("📊 Prediction Dashboard")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Predicted Final Grade",
            f"{predicted_grade:.2f} / 20"
        )

    with col2:
        percentage = (predicted_grade / 20) * 100

        st.metric(
            "Performance Percentage",
            f"{percentage:.1f}%"
        )

    # Progress bar
    st.subheader("Student Performance")

    st.progress(
        min(max(predicted_grade / 20, 0.0), 1.0)
    )

# Prediction history
st.subheader("Prediction History")

if st.session_state.history:

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(history_df)

    # Download history
    csv = history_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Prediction History",
        data=csv,
        file_name="student_predictions.csv",
        mime="text/csv"
    )

else:
    st.info("No predictions yet.")

