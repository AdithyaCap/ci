import streamlit as st
import pandas as pd
import pickle

# Load saved model, scaler, and training columns
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
train_columns = pickle.load(open("train_columns.pkl", "rb"))

st.title("churn Default Prediction System")

st.write("Enter the details below to check if the churn might default:")

# Example inputs (replace/add all 21 fields as needed)
Customer_Age = st.number_input("Customer Age", min_value=18, max_value=100, value=30)
Dependent_count = st.number_input("Dependent Count", min_value=0, max_value=10, value=0)
Gender = st.selectbox("Gender", ["M", "F"])
Education_Level = st.selectbox("Education Level", ["Graduate", "High School", "College", "Doctorate", "Uneducated"])
Marital_Status = st.selectbox("Marital Status", ["Married", "Single", "Divorced"])

# Collect inputs into DataFrame
input_data = pd.DataFrame({
    "Customer_Age": [Customer_Age],
    "Dependent_count": [Dependent_count],
    "Gender": [Gender],
    "Education_Level": [Education_Level],
    "Marital_Status": [Marital_Status],
    # Add all other fields here...
})

# Match columns with training data (handle one-hot encoding)
input_data = pd.get_dummies(input_data)
input_data = input_data.reindex(columns=train_columns, fill_value=0)

# Scale
input_scaled = scaler.transform(input_data)

# Predict
if st.button("Predict churn Default"):
    prediction = model.predict(input_scaled)
    if prediction[0] == 1:
        st.error("⚠ This churn is likely to default.")
    else:
        st.success("✅ This churn is unlikely to default.")
