import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

# App Config
st.set_page_config(page_title="Prediabetes Prediction", page_icon="🩺", layout="centered")

# Styling
st.markdown("""
    <style>
    .main {
        background-color: #f0f8ff;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 8px;
        padding: 10px 24px;
        font-size: 16px;
    }
    .stTextInput>div>div>input {
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.title("🩺 Prediabetes Risk Predictor")
st.markdown("Predict the likelihood of prediabetes based on health metrics.")

# Load Data
def load_data():
    df = pd.read_csv("Diabetes_pre.csv")
    df.drop(columns=["ID", "Screen_Time"], inplace=True)
    return df

# Train Model (runs once)
@st.cache_resource
def train_model():
    df = load_data()
    X = df.drop("Prediabetes", axis=1)
    y = df["Prediabetes"]

    le = {}
    for col in X.select_dtypes(include='object').columns:
        le[col] = pd.factorize(X[col])[0]
        X[col] = pd.factorize(X[col])[0]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(random_state=42)
    model.fit(X_scaled, y)

    return model, scaler, X.columns.tolist()

# Load model
model, scaler, feature_names = train_model()

# Sidebar Input
st.sidebar.header("Enter Your Details")
input_data = {}

for feature in feature_names:
    key = feature.lower()
    if key == "gender":
        input_data[feature] = st.sidebar.selectbox(f"{feature}", ["choose a gender", "Male", "Female"], key=feature)
    elif key == "age":
        input_data[feature] = st.sidebar.number_input(f"{feature}", min_value=0, step=1, format="%d", key=feature)
    elif key == "region":
        input_data[feature] = st.sidebar.selectbox(f"{feature}", ["choose your region","North", "South", "East", "West", "Central", "North-East"], key=feature)
    elif key == "parent_diabetes_type":
        input_data[feature] = st.sidebar.selectbox(f"{feature}", ["Yes", "No"], key=feature)
    elif key == "diabetes_type":
        input_data[feature] = st.sidebar.selectbox(f"{feature}", ["choose diabetes type", "None", "Type1", "Type2"], key=feature)
    elif key == "smoking":
        input_data[feature] = st.sidebar.selectbox(f"{feature}", ["Do you smoke?","Yes", "No"], key=feature)
    elif key == "alcohol_consumption":
        input_data[feature] = st.sidebar.selectbox(f"{feature}", ["Yes", "No"], key=feature)
    elif key == "dietary_habits":
        input_data[feature] = st.sidebar.selectbox(f"{feature}", ["Healthy", "Moderate", "Unhealthy"], key=feature)
    elif key == "physical_activity_level":
        input_data[feature] = st.sidebar.selectbox(f"{feature}", ["Active", "Moderate", "Sedentary"], key=feature)
    elif key == "family_history_diabetes":
        input_data[feature] = st.sidebar.selectbox(f"{feature}", ["Yes", "No"], key=feature)
    elif key == "bmi":
        input_data[feature] = st.sidebar.slider(f"{feature}", max_value=45.0, min_value=14.0, step=1.0, key=feature)
    elif key == "cholesterol_level":
        input_data[feature] = st.sidebar.slider(f"{feature}", max_value=300.0, min_value=30.0, step=1.0, key=feature)
    elif key == "fasting_blood_sugar":
        input_data[feature] = st.sidebar.slider(f"{feature}", max_value=300.0, min_value=60.0, step=1.0, key=feature)
    elif key == "genetic_risk_score":
        input_data[feature] = st.sidebar.slider(f"{feature}", max_value=100.0, min_value=0.0, step=1.0, key=feature)
    elif key == "hba1c":
        input_data[feature] = st.sidebar.slider(f"{feature}", max_value=300.0, min_value=4.0, step=1.0, key=feature)
    else:
        input_data[feature] = st.sidebar.number_input(f"{feature}", min_value=0.0, step=1.0, key=feature)

# Encode categorical input manually for prediction
encoded_input = input_data.copy()

# Binary encoding
binary_map = {"Yes": 1, "No": 0}
if "Gender" in encoded_input:
    encoded_input["Gender"] = 1 if encoded_input["Gender"] == "Male" else 0
if "Parent_Diabetes_Type" in encoded_input:
    encoded_input["Parent_Diabetes_Type"] = binary_map.get(encoded_input["Parent_Diabetes_Type"], 0)
if "Smoking" in encoded_input:
    encoded_input["Smoking"] = binary_map.get(encoded_input["Smoking"], 0)
if "Alcohol_Consumption" in encoded_input:
    encoded_input["Alcohol_Consumption"] = binary_map.get(encoded_input["Alcohol_Consumption"], 0)
if "Family_History_Diabetes" in encoded_input:
    encoded_input["Family_History_Diabetes"] = binary_map.get(encoded_input["Family_History_Diabetes"], 0)

# Region encoding
region_map = {"North": 0, "South": 1, "East": 2, "West": 3, "Central": 4, "North-East": 5}
if "Region" in encoded_input:
    encoded_input["Region"] = region_map.get(encoded_input["Region"], 0)

# Diabetes_Type encoding
diabetes_type_map = {"None": 0, "Type1": 1, "Type2": 2}
if "Diabetes_Type" in encoded_input:
    encoded_input["Diabetes_Type"] = diabetes_type_map.get(encoded_input["Diabetes_Type"], 0)

# Dietary_Habits encoding
diet_map = {"Healthy": 0, "Moderate": 1, "Unhealthy": 2}
if "Dietary_Habits" in encoded_input:
    encoded_input["Dietary_Habits"] = diet_map.get(encoded_input["Dietary_Habits"], 1)

# Physical_Activity_Level encoding
activity_map = {"Active": 0, "Moderate": 1, "Sedentary": 2}
if "Physical_Activity_Level" in encoded_input:
    encoded_input["Physical_Activity_Level"] = activity_map.get(encoded_input["Physical_Activity_Level"], 1)

# Predict Button
if st.sidebar.button("Predict"):
    input_df = pd.DataFrame([encoded_input])
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    prediction_proba = model.predict_proba(input_scaled)[0]

    st.subheader("Prediction Result")
    if prediction == 1:
        st.error(f"⚠️ High Risk: Likely Prediabetic\nConfidence: {round(prediction_proba[1]*100, 2)}%")
        st.markdown("### 🩺 Recommendation:")
        st.markdown("""
        - Consult a healthcare provider for further screening.
        - Adopt a balanced, low-sugar diet.
        - Engage in regular physical activity (e.g., walking 30 mins daily).
        - Maintain healthy weight and monitor BMI.
        - Reduce screen time and manage stress levels.
        """)
    else:
        st.success(f"✅ Low Risk: Not Prediabetic\nConfidence: {round(prediction_proba[0]*100, 2)}%")
        st.markdown("### 🩺 Recommendation:")
        st.markdown("""
        - Keep up the healthy lifestyle!
        - Continue regular health check-ups.
        - Maintain a balanced diet and stay physically active.
        """)

    st.markdown("---")
    st.markdown("### Feature Values You Entered:")
    st.write(pd.DataFrame([input_data]))

    st.markdown("---")
    st.markdown("Thank you for using our App")
    st.markdown("Cheers! GROUP3")
else:
    st.info("Please enter your details on the left and click Predict.")

##if st.sidebar.button("Clear Inputs"):
 #   for key in st.session_state.keys():
  #      del st.session_state[key]
   # st.experimental_rerun()