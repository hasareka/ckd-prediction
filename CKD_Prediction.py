import pandas as pd
import joblib

# ------------------ Load Model and Scaler ------------------ #
model = joblib.load("outputs/models/stacking_model_rf_meta.pkl")
scaler = joblib.load("outputs/models/standard_scaler.pkl")
selected_features = pd.read_csv("datasets/selected_features.csv")["Feature"].tolist()

# ------------------ At Risk Patient Input ------------------ #
new_data = pd.DataFrame([{
    'SerumCreatinine': 0.35,
    'GFR': 0.52,
    'Itching': 0.40,
    'ProteinInUrine': 0.30,
    'MuscleCramps': 0.42,
    'FastingBloodSugar': 0.33,
    'BUNLevels': 0.40,
    'SystolicBP': 0.05,
    'HbA1c': 0.044,
    'BMI': 0.146,
    'AlcoholConsumption': 0.22,
    'SleepQuality': 0.48,
    'DietQuality': 0.51,
    'SerumElectrolytesSodium': 0.57,
    'HemoglobinLevels': 0.53,
    'CholesterolHDL': 0.50,
    'QualityOfLifeScore': 0.56,
    'MedicationAdherence': 0.55,
    'NSAIDsUse': 0.25,
    'NauseaVomiting': 0.30,
'SerumElectrolytesPotassium':0.2, 'FatigueLevels':0.1
}])

# ------------------ Standardize Input ------------------ #
new_data = new_data[selected_features]
new_data_scaled = scaler.transform(new_data)

# ------------------ Predict ------------------ #
prob = model.predict_proba(new_data_scaled)[0][1]

def categorize(prob):
    if prob >= 0.7:
        return "CKD Positive"
    elif prob >= 0.4:
        return "CKD At Risk"
    else:
        return "CKD Negative"

risk = categorize(prob)
print(f"Predicted Probability: {prob:.4f}")
print(f"Risk Category: {risk}")
