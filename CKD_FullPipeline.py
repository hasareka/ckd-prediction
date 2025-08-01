# CKD_FullPipeline_SingleInput.py

import os
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# ===================================== #
#         Patient Input Section         #
# ===================================== #

patient_input = {
    'Age': 55, 'Gender': 1, 'BMI': 24, 'Smoking': 0, 'AlcoholConsumption': 0, 'PhysicalActivity': 4,
    'DietQuality': 3, 'SleepQuality': 3, 'FamilyHistoryKidneyDisease': 1, 'FamilyHistoryHypertension': 1,
    'FamilyHistoryDiabetes': 1, 'PreviousAcuteKidneyInjury': 0, 'UrinaryTractInfections': 0,
    'ACEInhibitors': 1, 'Diuretics': 0, 'NSAIDsUse': 0, 'Statins': 0, 'AntidiabeticMedications': 0,
    'Edema': 0, 'FatigueLevels': 2, 'NauseaVomiting': 1, 'MuscleCramps': 1, 'Itching': 0,
    'QualityOfLifeScore': 6, 'HeavyMetalsExposure': 0, 'OccupationalExposureChemicals': 0,
    'WaterQuality': 2, 'MedicalCheckupsFrequency': 2, 'MedicationAdherence': 3, 'HealthLiteracy': 3,
    'SerumCreatinine': 1.2, 'GFR': 50.0, 'ProteinInUrine': 2.0, 'FastingBloodSugar': 120.0,
    'SystolicBP': 140, 'BUNLevels': 30, 'CholesterolHDL': 45, 'HbA1c': 6.5, 'HemoglobinLevels': 11.5,
    'SerumElectrolytesSodium': 136, 'SerumElectrolytesPotassium': 4.5, 'SerumElectrolytesPhosphorus': 3.6,
    'SerumElectrolytesCalcium': 9.5, 'CholesterolLDL': 100, 'CholesterolTotal': 180,
    'CholesterolTriglycerides': 150
}


# ===================================== #
#           Step 1: CKD Prediction      #
# ===================================== #

print("\n=== CKD Prediction ===")

model_pred = joblib.load("outputs/models/stacking_model_rf_meta.pkl")
scaler_pred = joblib.load("outputs/models/standard_scaler.pkl")
selected_features = pd.read_csv("datasets/selected_features.csv")['Feature'].tolist()
selected_features = [f for f in selected_features if f != 'id']


# X_pred = pd.DataFrame([patient_input])[selected_features]
# X_scaled = scaler_pred.transform(X_pred)
X_raw = pd.DataFrame([patient_input])[selected_features]
X_scaled = scaler_pred.transform(X_raw)

proba = model_pred.predict_proba(X_scaled)[:, 1][0]


category = "CKD Negative" if proba < 0.4 else "CKD At Risk" if proba < 0.7 else "CKD Positive"
print(f"Prediction: {category} (Probability: {proba:.2f})")

# ===================================== #
#       Step 2: SHAP Explainability     #
# ===================================== #

print("\n=== SHAP Explainability ===")
model_xgb = joblib.load("outputs/models/xgboost_model.pkl")
explainer = shap.Explainer(model_xgb)
shap_values = explainer(pd.DataFrame(X_scaled, columns=X_raw.columns))

os.makedirs("outputs/xai", exist_ok=True)
shap.plots.waterfall(shap_values[0], max_display=10, show=False)
plt.tight_layout()
plt.savefig("outputs/xai/shap_waterfall_xgb_patient0.png")
plt.close()
print("SHAP values computed and waterfall plot saved.")

# Feature Descriptions
feature_descriptions = {
    "GFR": "A lower GFR means your kidneys are not filtering blood efficiently.",
    "SystolicBP": "High blood pressure can damage kidney blood vessels.",
    "SerumCreatinine": "Elevated creatinine may indicate impaired kidney function.",
    "BUNLevels": "High BUN levels are a sign that waste is building up in your blood.",
    "MuscleCramps": "This may result from imbalanced electrolytes due to kidney problems.",
    "ProteinInUrine": "Protein leakage into urine is a common sign of kidney damage.",
    "FastingBloodSugar": "High blood sugar may stress kidneys, especially with diabetes.",
    "CholesterolHDL": "Higher HDL (good cholesterol) is protective for your kidneys.",
    "Itching": "Chronic itching can be a sign of toxin buildup in kidney disease.",
    "FatigueLevels": "Fatigue is common when kidneys are not functioning properly.",
    "BMI": "A high or low BMI can affect kidney health and is associated with other risk factors.",
    "HbA1c": "Elevated HbA1c reflects poor long-term blood sugar control, increasing kidney risk.",
    "HemoglobinLevels": "Low hemoglobin may indicate anemia, often seen in chronic kidney disease.",
    "DietQuality": "Poor diet can worsen kidney function by increasing inflammation and toxins.",
    "SerumElectrolytesSodium": "Abnormal sodium levels can indicate impaired kidney regulation.",
    "SerumElectrolytesPotassium": "High potassium may result from reduced kidney excretion.",
    "SerumElectrolytesPhosphorus": "High phosphorus levels are common in advanced kidney disease.",
    "CholesterolLDL": "Elevated LDL (bad cholesterol) contributes to kidney and heart damage.",
    "CholesterolTotal": "High total cholesterol increases cardiovascular risk and may affect kidneys.",
    "PhysicalActivity": "Low physical activity is linked to poorer kidney outcomes and overall health.",
    "QualityOfLifeScore": "A lower quality of life may reflect complications or symptoms of kidney disease.",
    "MedicationAdherence": "Poor medication adherence can lead to faster progression of CKD.",
    "AlcoholConsumption": "Heavy alcohol use can worsen kidney function and increase blood pressure."
}

impact_direction = ['↑ Increases Risk' if val > 0 else '↓ Reduces Risk' for val in shap_values.values[0]]
explanation_df = pd.DataFrame({
    "Feature": selected_features,
    "Patient Value": X_raw.iloc[0].values,
    "Risk Impact": impact_direction,
    "SHAP Value": shap_values.values[0]
}).sort_values("SHAP Value", key=abs, ascending=False)
explanation_df["Why it matters"] = explanation_df["Feature"].map(feature_descriptions)
explanation_df.to_csv("outputs/xai/shap_explanation_table.csv", index=False)

summary_text = "The prediction was mainly influenced by:\n" + "\n".join(
    f"- {row['Feature']} = {row['Patient Value']} ({'increases' if 'Increases' in row['Risk Impact'] else 'reduces'} risk): {row['Why it matters'] or ''}"
    for _, row in explanation_df.head(5).iterrows()
)
with open("outputs/xai/shap_natural_explanation.txt", "w", encoding="utf-8") as f:
    f.write(summary_text)

# ===================================== #
#   Step 3: Lifestyle Recommendations   #
# ===================================== #

if category == "CKD At Risk":
    print("\n=== Step 3: Lifestyle Recommendations ===")

    model_rec = joblib.load("outputs/recommendation_model/recommendation_model.pkl")
    scaler_rec = joblib.load("outputs/recommendation_model/recommendation_scaler.pkl")
    rec_df = pd.read_csv("datasets/lifestyle_recommendations.csv")

    lifestyle_features = pd.read_csv("datasets/lifestyle_recommendations.csv")["Feature"].unique().tolist()

    # Get the expected feature names from the scaler
    expected_features = scaler_rec.feature_names_in_.tolist()

    # Filter and reorder patient_input to match expected features
    # X_rec = pd.DataFrame([patient_input])[expected_features]
    # X_rec_scaled = scaler_rec.transform(X_rec)
    X_rec_raw = pd.DataFrame([patient_input])[expected_features]
    # No scaling — keep values in raw format

    feature_importances = dict(zip(X_rec_raw .columns, model_rec.feature_importances_))
    top_features = sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)[:5]
    friendly_names = {
        "Smoking": "Smoking", "AlcoholConsumption": "Alcohol intake", "PhysicalActivity": "Physical activity",
        "DietQuality": "Diet quality", "SleepQuality": "Sleep quality", "MedicationAdherence": "Medication adherence",
        "HealthLiteracy": "Health literacy", "WaterQuality": "Water quality", "NSAIDsUse": "NSAID usage",
        "Edema": "Edema", "FatigueLevels": "Fatigue", "MuscleCramps": "Muscle cramps",
        "Itching": "Itching", "BMI": "BMI"
    }

    def find_recommendation(feature, value):
        match = rec_df[(rec_df["Feature"] == feature) & (rec_df["ValueCondition"].astype(str) == str(value))]
        if not match.empty:
            return match.iloc[0]["Recommendation"]
        if feature == "BMI":
            if value >= 30:
                return rec_df.query("Feature == 'BMI' and ValueCondition == '>=30'")["Recommendation"].values[0]
            elif value >= 25:
                return rec_df.query("Feature == 'BMI' and ValueCondition == '>=25'")["Recommendation"].values[0]
        return f"Your current status on '{friendly_names.get(feature, feature)}' may affect your CKD risk."

    report_lines = ["Personalized Recommendations Based on Top Risk Factors:\n"]
    for feature, _ in top_features:
        val = X_rec_raw.iloc[0][feature]
        impact = "increases" if val else "reduces"
        name = friendly_names.get(feature, feature)
        recommendation = find_recommendation(feature, val)
        report_lines.append(f"- {name} = {val} — {impact} risk:\n{recommendation}\n")

    os.makedirs("outputs/recommendations", exist_ok=True)
    with open("outputs/recommendations/patient_recommendations.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print("\n=== SHAP Explanation Summary ===")
    print(summary_text)

    print("\n=== Lifestyle Recommendations ===")
    print("\n".join(report_lines))

elif category == "CKD Positive":
    print("\n=== SHAP Explanation Summary ===")
    print(summary_text)
    print("\n=== Lifestyle Recommendations ===")
    print("You are likely to have Chronic Kidney Disease (CKD).")
    print("Please consult a healthcare professional for proper diagnosis and treatment.")
    print("Lifestyle recommendations are not generated for CKD-positive patients.")

else:
    print("\n=== Lifestyle Recommendations ===")
    print("You appear to have a healthy kidney profile. No specific lifestyle recommendations necessary.")