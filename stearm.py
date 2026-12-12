
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Student Result Prediction",
    page_icon="🎓",
    layout="wide"
)

# ---------------------------------
# CUSTOM CSS
# ---------------------------------

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
h1 {
    color: #243b64;
}
div[data-testid="stMetric"] {
    background-color: #ffffff;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------
# TITLE
# ---------------------------------

st.title("🎓 Student Result Prediction System")
st.write("Random Forest Machine Learning Application")

st.divider()

# ---------------------------------
# 1. CREATE DATASET
# ---------------------------------

data = {
    'Study_Hours': [1,2,3,4,5,6,7,8,2,3,
                    4,5,6,7,8,1,2,5,6,9],

    'Attendance': [40,50,60,65,70,80,90,95,45,55,
                   65,75,85,90,98,30,50,80,88,99],

    'Previous_Marks': [25,30,40,45,55,65,75,85,35,40,
                       50,60,70,80,90,20,35,65,75,95],

    'Assignment_Marks': [20,25,35,40,50,60,70,90,30,35,
                         45,55,65,75,95,15,30,60,80,98],

    'Sleep_Hours': [5,6,6,7,7,8,8,8,5,6,
                    7,7,8,8,9,4,5,7,8,9],

    'Result': [0,0,0,0,1,1,1,1,0,0,
               0,1,1,1,1,0,0,1,1,1]
}

df = pd.DataFrame(data)

# ---------------------------------
# 2. TRAIN MODEL
# ---------------------------------

X = df.drop('Result', axis=1)
y = df['Result']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

# ---------------------------------
# 3. SIDEBAR
# ---------------------------------

st.sidebar.title("🎓 Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Dataset",
        "Model Evaluation",
        "Student Prediction"
    ]
)

# ---------------------------------
# 4. DASHBOARD
# ---------------------------------

if page == "Dashboard":

    st.header("📊 Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Students", len(df))
    col2.metric("Model Accuracy", f"{accuracy * 100:.2f}%")
    col3.metric("Total Features", X.shape[1])

    st.subheader("Student Dataset Overview")

    st.dataframe(df, use_container_width=True)

    st.subheader("Student Result Distribution")

    result_counts = df['Result'].value_counts().sort_index()

    fig, ax = plt.subplots()

    ax.bar(
        ["Fail", "Pass"],
        [result_counts.get(0, 0), result_counts.get(1, 0)]
    )

    ax.set_ylabel("Number of Students")
    ax.set_title("Pass vs Fail Students")

    st.pyplot(fig)

# ---------------------------------
# 5. DATASET
# ---------------------------------

elif page == "Dataset":

    st.header("📁 Student Dataset")

    st.dataframe(df, use_container_width=True)

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])

    st.subheader("Statistical Summary")

    st.write(df.describe())

# ---------------------------------
# 6. MODEL EVALUATION
# ---------------------------------

elif page == "Model Evaluation":

    st.header("📈 Model Evaluation")

    st.metric(
        "Random Forest Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    st.subheader("Confusion Matrix")

    fig, ax = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fail", "Pass"],
        yticklabels=["Fail", "Pass"],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Fail", "Pass"],
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose(),
        use_container_width=True
    )

    st.subheader("Feature Importance")

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    }).sort_values(
        by="Importance",
        ascending=False
    )

    fig, ax = plt.subplots()

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
        ax=ax
    )

    ax.set_title("Random Forest Feature Importance")

    st.pyplot(fig)

# ---------------------------------
# 7. STUDENT PREDICTION
# ---------------------------------

elif page == "Student Prediction":

    st.header("🔍 Predict Student Result")

    st.write("Enter the student's academic details below.")

    with st.form("student_form"):

        col1, col2 = st.columns(2)

        with col1:

            study = st.number_input(
                "Study Hours",
                min_value=0.0,
                max_value=24.0,
                value=5.0
            )

            attendance = st.number_input(
                "Attendance Percentage",
                min_value=0.0,
                max_value=100.0,
                value=75.0
            )

            previous = st.number_input(
                "Previous Marks",
                min_value=0.0,
                max_value=100.0,
                value=60.0
            )

        with col2:

            assignment = st.number_input(
                "Assignment Marks",
                min_value=0.0,
                max_value=100.0,
                value=60.0
            )

            sleep = st.number_input(
                "Sleep Hours",
                min_value=0.0,
                max_value=24.0,
                value=7.0
            )

        submit = st.form_submit_button(
            "Predict Student Result",
            use_container_width=True
        )

    if submit:

        new_student = pd.DataFrame([{
            'Study_Hours': study,
            'Attendance': attendance,
            'Previous_Marks': previous,
            'Assignment_Marks': assignment,
            'Sleep_Hours': sleep
        }])

        prediction = model.predict(new_student)

        probability = model.predict_proba(new_student)

        pass_probability = probability[0][1] * 100

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        col1.metric(
            "Pass Probability",
            f"{pass_probability:.2f}%"
        )

        col2.metric(
            "Fail Probability",
            f"{probability[0][0] * 100:.2f}%"
        )

        if prediction[0] == 1:

            st.success("🎉 Prediction: STUDENT WILL PASS")

        else:

            st.error("⚠️ Prediction: STUDENT MAY FAIL")

        st.progress(float(pass_probability / 100))

        st.subheader("Student Input Details")

        st.dataframe(
            new_student,
            use_container_width=True
        )

st.divider()

st.caption("Student Result Prediction | Random Forest Classifier | Python + Streamlit")
