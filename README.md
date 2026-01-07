# 🩺 Agentic AI Medical Triage Assistant for Diabetes Prediction

## 📌 Project Overview
This project is an **end-to-end Machine Learning–based Medical Triage Assistant** that predicts diabetes risk using patient health data and enhances the prediction with an **Agentic AI decision-making layer**.

Unlike traditional ML systems that only provide predictions, this system:
- Classifies patient risk levels
- Explains model decisions
- Handles uncertainty
- Suggests ethical clinical actions

The project is designed for **academic submission** as well as **portfolio demonstration**.

---

## 🎯 Objectives
- Predict diabetes risk using Machine Learning
- Perform automated medical triage (Low / Medium / High risk)
- Provide explainable AI outputs for clinical transparency
- Handle class imbalance and uncertainty
- Demonstrate Agentic AI behavior

---

## 🧠 System Architecture

---

## 📊 Dataset
- CSV dataset inspired by PIMA Indians Diabetes Dataset
- Features:
  - Pregnancies
  - Glucose
  - BloodPressure
  - SkinThickness
  - Insulin
  - BMI
  - DiabetesPedigreeFunction
  - Age
- Target:
  - 0 → Non-Diabetic
  - 1 → Diabetic

---

## ⚙️ Technologies Used
- Python
- Pandas & NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Streamlit

---

## 🧪 Machine Learning Pipeline
- Data preprocessing
- Feature scaling
- Class imbalance handling (SMOTE)
- Logistic Regression model training
- Model evaluation using ROC-AUC score

---

## 🤖 Agentic AI Functionality
The Agentic AI layer:
- Interprets prediction probabilities
- Categorizes risk levels
- Provides triage recommendations
- Flags uncertainty in predictions

### Risk Levels
| Probability Range | Risk Level |
|------------------|-----------|
| < 0.30 | Low Risk |
| 0.30 – 0.60 | Medium Risk |
| > 0.60 | High Risk |

---

## 🔍 Explainability
- Feature importance derived from Logistic Regression coefficients
- Improves transparency and trust in predictions

---

## ⚠️ Ethical Considerations
- This system assists medical professionals
- Not a replacement for doctors
- Predictions are probabilistic and may vary
- Patient data privacy is respected

---

## ▶️ How to Run the Project

### Install Dependencies
```bash
pip install streamlit pandas scikit-learn imbalanced-learn
