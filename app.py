# Gender was enumertated to 0 for Male and 1 for Female
# Churn was enumertated to 0 for No and 1 for Yes
# Scalar is imported as scaler.pkl
# Model is exported as model.pkl
# Order of the X is Age, Gender, Tenure, MonthlyCharges

import streamlit as st
import joblib
import numpy as np

scaler = joblib.load("scaler.pkl")
model = joblib.load("model.pkl")

st.title("Churn Prediction")

st.divider()

st.write("Please fill in the details below:")

age = st.number_input("Enter Age:", min_value=0, max_value=100, value=30, step=1)

tenure = st.number_input("Enter Tenure:", min_value=0, max_value=130, value=10)

monthly_charges = st.number_input("Enter Monthly Charges:", min_value=30, max_value=150)

gender = st.selectbox("Select Gender:", ["Male", "Female"])

st.divider()

predictbutton = st.button("Predict")

st.divider()

if predictbutton:
    gender_selected = 1 if gender == "Female" else 0

    X = [age, gender_selected, tenure, monthly_charges]
    X1 = np.array(X)
    X_array = scaler.transform([X1])
    prediction = model.predict(X_array)[0]
    
    print("Prediction:", prediction)  # Add this line to print the prediction value
    
    predicted = "Churn" if prediction == 1 else "No Churn"
    st.balloons()
    st.write(f"Predicted Churn: {predicted}")

else:
    st.write("Please fill in the details above.")
