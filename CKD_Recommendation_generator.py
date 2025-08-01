import numpy as np
import pandas as pd
import joblib
import os

# ------------------ Load Models and Scalers ------------------ #
model = joblib.load("outputs/recommendation_model/recommendation_model.pkl")
scaler = joblib.load("outputs/recommendation_model/recommendation_scaler.pkl")

# ------------------ Load Recommendation Dataset ------------------ #
rec_df = pd.read_csv("datasets/lifestyle_recommendations.csv")

# ------------------ Patient Input ------------------ #
new_patient = [{
    'Age': 52, 'Gender': 1, 'BMI': 29, 'Smoking': 1, 'AlcoholConsumption': 1,
    'PhysicalActivity': 1, 'DietQuality': 2, 'SleepQuality': 2, 'FamilyHistoryKidneyDisease': 1,
    'FamilyHistoryHypertension': 1, 'FamilyHistoryDiabetes': 1, 'PreviousAcuteKidneyInjury': 0,
    'UrinaryTractInfections': 1, 'ACEInhibitors': 1, 'Diuretics': 0, 'NSAIDsUse': 1,
    'Statins': 1, 'AntidiabeticMedications': 1, 'Edema': 1, 'FatigueLevels': 2,
    'NauseaVomiting': 1, 'MuscleCramps': 1, 'Itching': 1, 'QualityOfLifeScore': 5,
    'HeavyMetalsExposure': 1, 'OccupationalExposureChemicals': 0, 'WaterQuality': 2,
    'MedicalCheckupsFrequency': 1, 'MedicationAdherence': 2, 'HealthLiteracy': 2
}]
X_new = pd.DataFrame(new_patient)
X_new_scaled = scaler.transform(X_new)

# ------------------ Friendly Labels ------------------ #
friendly_names = {
    "Smoking": "Smoking",
    "AlcoholConsumption": "Alcohol intake",
    "PhysicalActivity": "Physical activity",
    "DietQuality": "Diet quality",
    "SleepQuality": "Sleep quality",
    "MedicationAdherence": "Medication adherence",
    "HealthLiteracy": "Health literacy",
    "WaterQuality": "Water quality",
    "NSAIDsUse": "NSAID usage",
    "Edema": "Edema",
    "FatigueLevels": "Fatigue",
    "MuscleCramps": "Muscle cramps",
    "Itching": "Itching",
    "BMI": "BMI"
}

# ------------------ Feature Importances ------------------ #
feature_importances = dict(zip(X_new.columns, model.feature_importances_))
sorted_features = sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)
top_features = sorted_features[:5]


# ------------------ Match Recommendations ------------------ #
def find_recommendation(feature, value):
    # Look for exact match
    match = rec_df[(rec_df["Feature"] == feature) & (rec_df["ValueCondition"].astype(str) == str(value))]
    if not match.empty:
        return match.iloc[0]["Recommendation"]

    # Check for custom logic (e.g., BMI >= 25)
    if feature == "BMI":
        if value >= 30:
            return rec_df[(rec_df["Feature"] == "BMI") & (rec_df["ValueCondition"] == ">=30")].iloc[0]["Recommendation"]
        elif value >= 25:
            return rec_df[(rec_df["Feature"] == "BMI") & (rec_df["ValueCondition"] == ">=25")].iloc[0]["Recommendation"]

    return f"Your current status on '{friendly_names.get(feature, feature)}' may affect your CKD risk. Please consult a healthcare provider."


# ------------------ Build Report ------------------ #
report_lines = ["Personalized Recommendations Based on Top Risk Factors:\n"]

for feature, importance in top_features:
    val = X_new.iloc[0][feature]

    impact = "increases" if val else "reduces"
    name = friendly_names.get(feature, feature)
    recommendation = find_recommendation(feature, val)

    report_lines.append(f"{name} = {val} — {impact} risk:\n{recommendation}\n")

# ------------------ Save Output ------------------ #
os.makedirs("outputs/recommendations", exist_ok=True)
with open("outputs/recommendations/patient_recommendations.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print("Personalized recommendations saved successfully.")
