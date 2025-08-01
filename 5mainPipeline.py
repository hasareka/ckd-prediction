import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import numpy as np

# ------------------ Load Main Models and Data ------------------ #
stacking_model = joblib.load("outputs/models/stacking_model_rf_meta.pkl")
shap_model = joblib.load("outputs/models/lightgbm_model.pkl")
scaler = joblib.load("outputs/models/standard_scaler.pkl")
selected_features = pd.read_csv("datasets/selected_features.csv")["Feature"].tolist()

# ------------------ Load Life style Model ------------------ #
lifestyle_model = joblib.load("outputs/recommendation_model/lifestyle_model.pkl")
lifestyle_scaler = joblib.load("outputs/recommendation_model/lifestyle_scaler.pkl")
# lifestyle_model = joblib.load("outputs/recommendation_model/recommendation_model.pkl")
# lifestyle_scaler = joblib.load("outputs/recommendation_model/recommendation_scaler.pkl")
lifestyle_features = [
    'Age', 'Gender', 'BMI', 'Smoking', 'AlcoholConsumption', 'PhysicalActivity',
    'DietQuality', 'SleepQuality', 'FamilyHistoryKidneyDisease', 'FamilyHistoryHypertension',
    'FamilyHistoryDiabetes', 'PreviousAcuteKidneyInjury', 'UrinaryTractInfections',
    'ACEInhibitors', 'Diuretics', 'NSAIDsUse', 'Statins', 'AntidiabeticMedications',
    'Edema', 'FatigueLevels', 'NauseaVomiting', 'MuscleCramps', 'Itching',
    'QualityOfLifeScore', 'HeavyMetalsExposure', 'OccupationalExposureChemicals',
    'WaterQuality', 'MedicalCheckupsFrequency', 'MedicationAdherence', 'HealthLiteracy'
]

# ------------------ Input Data ------------------ #
input_data = pd.DataFrame([{
    'SerumCreatinine': 0.35, 'GFR': 0.52, 'Itching': 0.40, 'ProteinInUrine': 0.30, 'MuscleCramps': 0.42,'FastingBloodSugar': 0.33, 'BUNLevels': 0.40, 'SystolicBP': 0.05, 'HbA1c': 0.044, 'BMI': 0.146,'AlcoholConsumption': 0.22, 'SleepQuality': 0.48, 'DietQuality': 0.51, 'SerumElectrolytesSodium': 0.57,
    'HemoglobinLevels': 0.53, 'CholesterolHDL': 0.50, 'QualityOfLifeScore': 0.56, 'MedicationAdherence': 0.55,'NSAIDsUse': 0.25, 'NauseaVomiting': 0.30, 'SerumElectrolytesPotassium': 0.2, 'FatigueLevels': 0.1
}])

patient_lifestyle_input = {
    'Age': 52, 'Gender': 1, 'BMI': 29, 'Smoking': 1, 'AlcoholConsumption': 9, 'PhysicalActivity': 1,'DietQuality': 2, 'SleepQuality': 2, 'FamilyHistoryKidneyDisease': 1, 'FamilyHistoryHypertension': 1,
    'FamilyHistoryDiabetes': 1, 'PreviousAcuteKidneyInjury': 0, 'UrinaryTractInfections': 1,'ACEInhibitors': 1, 'Diuretics': 0, 'NSAIDsUse': 1, 'Statins': 1, 'AntidiabeticMedications': 1,
    'Edema': 1, 'FatigueLevels': 2, 'NauseaVomiting': 1, 'MuscleCramps': 1, 'Itching': 1,'QualityOfLifeScore': 5, 'HeavyMetalsExposure': 1, 'OccupationalExposureChemicals': 0,'WaterQuality': 2, 'MedicalCheckupsFrequency': 1, 'MedicationAdherence': 2, 'HealthLiteracy': 2
}

input_df = pd.DataFrame([patient_lifestyle_input])[lifestyle_features]
input_scaled = scaler.transform(input_data[selected_features])

# ------------------ Main Prediction ------------------ #
prob = stacking_model.predict_proba(input_scaled)[0][1]
def categorize(prob):
    if prob >= 0.7:
        return "CKD Positive"
    elif prob >= 0.4:
        return "CKD At Risk"
    else:
        return "CKD Negative"
risk_category = categorize(prob)

# ------------------ SHAP for Main Prediction ------------------ #
background_data = pd.read_csv("datasets/preprocessed_dataset.csv")[selected_features]
background_scaled = scaler.transform(background_data)
background_scaled_df = pd.DataFrame(background_scaled, columns=selected_features)  # Named columns

input_scaled_df = pd.DataFrame(input_scaled, columns=selected_features)  # Named input

explainer = shap.Explainer(shap_model, background_scaled_df)
shap_vals = explainer(input_scaled_df)
shap_contribs = shap_vals[0].values
top_indices = np.argsort(np.abs(shap_contribs))[::-1][:3]
top_features = [selected_features[i] for i in top_indices]

# ------------------ Final Output ------------------ #
print("\nCKD Prediction Result")
print(f"Predicted Probability: {prob:.4f}")
print(f"Category: {risk_category}")

if risk_category in ["CKD Positive", "CKD At Risk"]:
    print("\nTop factors contributing to this prediction:")
    for i, feat in enumerate(top_features, 1):
        print(f"{i}. {feat} — significantly influenced the result.")

   # waterfall plot
    plt.figure()
    shap.plots.waterfall(shap_vals[0], show=False)
    plt.tight_layout()
    plt.savefig("outputs/plots/shap_waterfall_patient.png")
    plt.close()
    print("SHAP waterfall plot saved as 'shap_waterfall_patient.png'")

# ------------------ SHAP Summary Plot (Global) ------------------ #
summary_vals = explainer(background_scaled_df)

plt.figure()
shap.summary_plot(summary_vals, background_scaled_df, show=False)
plt.tight_layout()
plt.savefig("outputs/plots/shap_summary_global.png")
plt.close()
print("SHAP summary plot saved as 'shap_summary_global.png'")



# ------------------ Lifestyle SHAP Recommendations ------------------ #
if risk_category == "CKD At Risk":
    print("\nLifestyle Recommendations based on SHAP + Medical Guidelines:")

    # SHAP for lifestyle model
    input_df_scaled = lifestyle_scaler.transform(input_df)
    lifestyle_background = pd.read_csv("datasets/recommendation_dataset.csv")[lifestyle_features]
    lifestyle_background_scaled = lifestyle_scaler.transform(lifestyle_background)

    lifestyle_explainer = shap.Explainer(lifestyle_model, lifestyle_background_scaled)
    shap_vals_lifestyle = lifestyle_explainer(input_df_scaled)

    shap_contribs_lifestyle = shap_vals_lifestyle[0].values
    top_lifestyle_indices = np.argsort(np.abs(shap_contribs_lifestyle).flatten())[::-1]

    # Ensure indices are within bounds
    valid_top_lifestyle_indices = [i for i in top_lifestyle_indices if i < len(lifestyle_features)][:5]
    top_lifestyle_features = [lifestyle_features[i] for i in valid_top_lifestyle_indices]

    # Load recommendation rules
    rec_df = pd.read_csv("datasets/final_lifestyle_recommendations_cleaned.csv")
    rec_df["SHAPImpact"] = pd.to_numeric(rec_df["SHAPImpact"], errors="coerce").fillna(0.0)

    # Sort rules so more specific conditions are evaluated first
    def get_numeric_value(cond):
        try:
            for op in [">=", "<=", ">", "<"]:
                if cond.startswith(op):
                    return float(cond.replace(op, "").strip())
            return 0
        except:
            return 0

    rec_df["ConditionValue"] = rec_df["ValueCondition"].apply(get_numeric_value)
    rec_df.sort_values(by="ConditionValue", ascending=False, inplace=True)

    def evaluate_condition(condition, value):
        try:
            condition = str(condition).strip()
            if condition.startswith(">="):
                return float(value) >= float(condition[2:])
            elif condition.startswith("<="):
                return float(value) <= float(condition[2:])
            elif condition.startswith(">"):
                return float(value) > float(condition[1:])
            elif condition.startswith("<"):
                return float(value) < float(condition[1:])
            elif condition.startswith("=="):
                return str(value) == condition[2:]
            else:
                return False
        except Exception as e:
            print(f"Error evaluating condition: {condition} on value {value} → {e}")
            return False

    printed = 0
    all_lifestyle_features = top_lifestyle_features + [f for f in lifestyle_features if f not in top_lifestyle_features]

    for feature in all_lifestyle_features:
        value = patient_lifestyle_input.get(feature)
        if value is None:
            continue

        matches = rec_df[rec_df["Feature"] == feature]

        for _, row in matches.iterrows():
            if evaluate_condition(row["ValueCondition"], value):
                recommendation_text = row["Recommendation"].replace("\\n", "\n")
                print(f"{feature} = {value}")
                print(f"Recommendation:\n{recommendation_text}\n")
                printed += 1
                break  # Only one recommendation per feature
        if printed >= 5:
            break

    if printed == 0:
        print("No lifestyle-specific recommendations matched the current input.")

    if printed == 0:
        print("No lifestyle-specific recommendations matched the current input.")

elif risk_category == "CKD Positive":
    print("\nYou are likely to have Chronic Kidney Disease (CKD).")
    print("Please consult a healthcare professional for proper diagnosis and treatment.")
elif risk_category == "CKD Negative":
    print("\nYou are currently not at risk of CKD.")
    print("Continue maintaining a healthy lifestyle with regular checkups.")
