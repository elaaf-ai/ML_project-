
# Agentic AI Medical Triage Assistant
# Diabetes Prediction (PIMA Dataset)

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from imblearn.over_sampling import SMOTE


# DATA LOADING

@st.cache_data
def load_data():
    df = pd.read_csv("diabetes.csv")
    return df


# DATA PREPROCESSING

def preprocess_data(df):
    cols_with_zero = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in cols_with_zero:
        df[col] = df[col].replace(0, df[col].median())

    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

    return X_resampled, y_resampled, scaler, X.columns


# MODEL TRAINING

@st.cache_resource
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)

    return model, auc


# AGENTIC AI TRIAGE LOGIC

def triage_agent(probability):
    if probability < 0.30:
        return "Low Risk", "Maintain healthy lifestyle. Annual medical screening advised."
    elif probability < 0.60:
        return "Medium Risk", "Lifestyle intervention recommended. Re-test blood glucose in 3 months."
    else:
        return "High Risk", "Immediate clinical consultation and diagnostic testing required."


# UNCERTAINTY HANDLING

def uncertainty_check(prob):
    if 0.45 <= prob <= 0.55:
        return "⚠ Prediction uncertainty is high. Recommend additional diagnostic tests."
    return "Prediction confidence is acceptable."



def explain_model(model, feature_names):
    importance = model.coef_[0]
    explanation = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": importance,
        "Absolute Importance": np.abs(importance)
    }).sort_values(by="Absolute Importance", ascending=False)
    return explanation

# PATIENT REPORT TABLE

def build_patient_table(preg, glu, bp, skin, insulin, bmi, dpf, age, prob, risk, action):
    data = {
        "Clinical Parameter": [
            "Pregnancies", "Glucose", "Blood Pressure", "Skin Thickness",
            "Insulin", "BMI", "Diabetes Pedigree Function", "Age",
            "Predicted Risk Probability", "Risk Level", "Prescription"
        ],
        "Patient Value": [
            preg, glu, bp, skin, insulin, bmi, dpf, age,
            round(prob, 3), risk, action
        ]
    }
    return pd.DataFrame(data)


# STREAMLIT UI

st.set_page_config(page_title="Medical Triage Assistant", layout="centered")

st.title("🩺 Medical Triage Assistant")
st.write("**Clinical Diabetes Risk Screening System**")

df = load_data()
X, y, scaler, feature_names = preprocess_data(df)
model, auc = train_model(X, y)

st.subheader("📊 Model Performance")
st.write(f"**ROC-AUC Score:** {round(auc, 3)}")

st.subheader("🧍 Patient Information")

preg = st.number_input("Pregnancies", 0, 20, 1)
glu = st.number_input("Glucose", 50, 200, 120)
bp = st.number_input("Blood Pressure", 40, 140, 70)
skin = st.number_input("Skin Thickness", 5, 80, 20)
insulin = st.number_input("Insulin", 15, 300, 80)
bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.05, 2.5, 0.5)
age = st.number_input("Age", 10, 100, 30)

if st.button("🔍 Assess Risk"):

    input_data = np.array([[preg, glu, bp, skin, insulin, bmi, dpf, age]])
    input_scaled = scaler.transform(input_data)
    probability = model.predict_proba(input_scaled)[0][1]

    risk, action = triage_agent(probability)
    uncertainty = uncertainty_check(probability)

    #  TRIAGE OUTPUT 
    st.subheader("🧠 Agentic AI Decision")
    st.write(f"**Predicted Diabetes Risk Probability:** {round(probability, 3)}")
    st.write(f"**Risk Category:** {risk}")
    st.write(f"**Recommended Action:** {action}")
    st.write(f"**Uncertainty Check:** {uncertainty}")

    if risk == "Low Risk":
        st.success("🟢 Low risk detected. Preventive care recommended.")
    elif risk == "Medium Risk":
        st.warning("🟡 Moderate risk detected. Lifestyle improvement advised.")
    else:
        st.error("🔴 High risk detected. Immediate medical attention required.")

    #  PATIENT REPORT

    st.subheader("📋 Patient Clinical Summary")

    patient_table = build_patient_table(
        preg, glu, bp, skin, insulin, bmi, dpf, age,
        probability, risk, action
    )

    patient_table_display = patient_table.copy()
    patient_table_display.insert(0, "No.", range(1, len(patient_table_display) + 1))

    st.dataframe(
        patient_table_display.style
            .set_properties(subset=["No."], **{"width": "70px", "text-align": "center", "font-weight": "bold"})
            .set_properties(subset=["Clinical Parameter"], **{"width": "420px", "font-weight": "bold"}),
        use_container_width=True,
        hide_index=True
    )

    # EXPLAINABILITY 
    st.subheader("🔍 Model Explainability")
    explanation = explain_model(model, feature_names)
    st.dataframe(explanation.style.format({
        "Coefficient": "{:.4f}",
        "Absolute Importance": "{:.4f}"
    }))
    st.caption("Positive coefficients increase diabetes risk; negative coefficients reduce risk.")

    #  PRESCRIPTION 
    st.subheader("🧾 AI-Generated Preventive Prescription")
    st.info(f"""
    Risk Level: {risk}  
    Estimated Probability: {round(probability,3)}

    Clinical Recommendation:
    {action}

    ⚠ This system supports clinicians and does not replace professional medical diagnosis.
    """)

    #  ETHICAL NOTICE 
    st.subheader("⚖️ Ethical & Clinical Notice")
    st.write("""
    • This system is a clinical decision-support tool, not a diagnostic system.  
    • Predictions are probabilistic and subject to uncertainty.  
    • Model transparency is ensured through explainable coefficients.  
    • Patient data privacy and fairness principles are respected.  
    """)

st.markdown("---")
st.caption("Agentic AI + Explainable Machine Learning | University Project")
