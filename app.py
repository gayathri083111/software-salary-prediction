import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Salary Prediction App",
    page_icon="💼",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background-color: #f5f7fa;
}
.main {
    background-color: #ffffff;
    padding: 25px;
    border-radius: 15px;
}
h1 {
    color: #2c7be5;
}
.stButton>button {
    background-color: #2c7be5;
    color: white;
    font-size: 18px;
    border-radius: 10px;
    height: 50px;
    width: 100%;
}
.stButton>button:hover {
    background-color: #1a5dcc;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODELS ----------------
lr_model = joblib.load("linear_regression_salary_model.pkl")
poly_model = joblib.load("polynomial_salary_model.pkl")
poly = joblib.load("polynomial_transformer.pkl")
dt_model = joblib.load("decision_tree_salary_model.pkl")
rf_model = joblib.load("random_forest_salary_model.pkl")
svr_model = joblib.load("svr_salary_model.pkl")
scaler = joblib.load("scaler.pkl")

# ⭐ FINAL FIX: USE TRAINING FEATURES FROM SCALER ⭐
X_columns = list(scaler.feature_names_in_)

# ---------------- TITLE ----------------
st.markdown("<h1 style='text-align:center;'>💼 Software Engineer Salary Prediction</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:gray;'>Machine Learning based salary prediction system</p>", unsafe_allow_html=True)
st.divider()

# ---------------- SIDEBAR ----------------
st.sidebar.title("⚙️ Model Selection")
model_choice = st.sidebar.radio(
    "Choose Prediction Model",
    (
        "Linear Regression",
        "Polynomial Regression",
        "Decision Tree",
        "Random Forest",
        "Support Vector Regression"
    )
)
st.sidebar.info("Fill details → Click Predict")

# ---------------- INPUT SECTION ----------------
st.subheader("🧾 Enter Employee Details")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", 18, 65, 24)
    experience = st.number_input("Years of Experience", 0, 40, 2)

with col2:
    gender = st.selectbox("Gender", ["Male", "Female"])
    education = st.selectbox("Education Level", ["Bachelor's", "Master's", "PhD"])

with col3:
    job_titles = sorted(
        col.replace("Job Title_", "")
        for col in X_columns if col.startswith("Job Title_")
    )
    job_title = st.selectbox("Job Title", job_titles)

# ---------------- BUILD INPUT DATA ----------------
input_dict = {col: 0 for col in X_columns}

# numeric
input_dict["Age"] = age
input_dict["Years of Experience"] = experience

# gender
if gender == "Male" and "Gender_Male" in input_dict:
    input_dict["Gender_Male"] = 1

# education
if education == "Master's" and "Education Level_Master's" in input_dict:
    input_dict["Education Level_Master's"] = 1
elif education == "PhD" and "Education Level_PhD" in input_dict:
    input_dict["Education Level_PhD"] = 1

# job title
job_col = f"Job Title_{job_title}"
if job_col in input_dict:
    input_dict[job_col] = 1

input_df = pd.DataFrame([input_dict])
input_df = input_df[X_columns]   # exact order

# ---------------- PREDICTION ----------------
st.divider()

if st.button("💰 Predict Salary"):
    if model_choice in [
        "Linear Regression",
        "Polynomial Regression",
        "Support Vector Regression"
    ]:
        input_scaled = scaler.transform(input_df)

    if model_choice == "Linear Regression":
        prediction = lr_model.predict(input_scaled)

    elif model_choice == "Polynomial Regression":
        poly_input = poly.transform(input_scaled)
        prediction = poly_model.predict(poly_input)

    elif model_choice == "Decision Tree":
        prediction = dt_model.predict(input_df)

    elif model_choice == "Random Forest":
        prediction = rf_model.predict(input_df)

    else:
        prediction = svr_model.predict(input_scaled)

    st.markdown(
        f"""
        <div style='background-color:#e7f1ff;
                    padding:25px;
                    border-radius:15px;
                    text-align:center;
                    font-size:28px;
                    color:#1a5dcc;'>
            💵 <b>Predicted Salary</b><br>
            ₹ {prediction[0]:,.2f}
        </div>
        """,
        unsafe_allow_html=True
    )

# ---------------- FOOTER ----------------
st.divider()
st.markdown(
    "<p style='text-align:center;color:gray;'>Built with ❤️ using Streamlit & Machine Learning</p>",
    unsafe_allow_html=True
)