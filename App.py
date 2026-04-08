import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
import pickle

# Load model
model = tf.keras.models.load_model('model.h5')

# Load encoders & scaler
with open('oneHoteEncoder.pkl', 'rb') as file:
    onehot_encoder_geo = pickle.load(file)

with open('LabelEncoder_gender.pkl', 'rb') as file:
    label_encoder_gender = pickle.load(file)

with open('Scalar.pkl', 'rb') as file:
    scaler = pickle.load(file)

# ---------------- UI ---------------- #
st.title('Customer Churn Prediction')

# Inputs
geography = st.selectbox('Geography', onehot_encoder_geo.categories_[0])
gender = st.selectbox('Gender', label_encoder_gender.classes_)
age = st.slider('Age', 18, 92)
balance = st.number_input('Balance', value=0.0)
credit_score = st.number_input('Credit Score', value=600)
estimated_salary = st.number_input('Estimated Salary', value=50000.0)
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])

# ---------------- Prediction ---------------- #
if st.button('Predict'):

    # Create input dataframe
    input_data = {
        'CreditScore': credit_score,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_of_products,
        'HasCrCard': has_cr_card,
        'IsActiveMember': is_active_member,
        'EstimatedSalary': estimated_salary,
        'Geography': geography
    }

    input_df = pd.DataFrame([input_data])

    # Encode Gender
    input_df['Gender'] = label_encoder_gender.transform(input_df['Gender'])

    # Encode Geography (OneHotEncoder)
    geo_encoded = onehot_encoder_geo.transform(input_df[['Geography']])

    # Convert sparse → dense (IMPORTANT)
    geo_encoded = geo_encoded.toarray() if hasattr(geo_encoded, "toarray") else geo_encoded

    # Create DataFrame with correct columns
    geo_columns = onehot_encoder_geo.get_feature_names_out(['Geography'])

    # Handle drop='first' or mismatch safely
    geo_encoded_df = pd.DataFrame(
        geo_encoded,
        columns=geo_columns[:geo_encoded.shape[1]]
    )

    # Combine all features
    input_df = pd.concat([input_df.drop('Geography', axis=1), geo_encoded_df], axis=1)

    # Scale features
    input_scaled = scaler.transform(input_df)

    # Prediction
    prediction = model.predict(input_scaled)
    prediction_proba = prediction[0][0]

    # Output
    if prediction_proba > 0.5:
        st.error(f'Customer is likely to churn ({prediction_proba:.2f})')
    else:
        st.success(f'Customer is NOT likely to churn ({prediction_proba:.2f})')