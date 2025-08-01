import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import os

# ------------------ Load XGBoost model and scaler ------------------ #
model = joblib.load("outputs/models/xgboost_model.pkl")  # adjust filename if needed
scaler = joblib.load("outputs/models/standard_scaler.pkl")

# ------------------ Load Selected Features ------------------ #
selected_features = pd.read_csv("datasets/selected_features.csv")['Feature'].tolist()
if 'id' in selected_features:
    selected_features.remove('id')

# ------------------ Manually Enter New Patient Data ------------------ #
new_patients = [{
    'SerumCreatinine': 1.2, 'GFR': 50.0, 'ProteinInUrine': 2.0, 'FastingBloodSugar': 120.0,
    'MuscleCramps': 1, 'Itching': 0, 'SystolicBP': 140, 'BUNLevels': 30,
    'AlcoholConsumption': 0, 'CholesterolHDL': 45, 'FatigueLevels': 2, 'DietQuality': 3,
    'HemoglobinLevels': 11.5, 'SerumElectrolytesSodium': 136, 'HbA1c': 6.5, 'BMI': 24,
    'CholesterolLDL': 100, 'QualityOfLifeScore': 6, 'SerumElectrolytesPotassium': 4.5,
    'CholesterolTotal': 180, 'MedicationAdherence': 3, 'PhysicalActivity': 4,
    'SerumElectrolytesPhosphorus': 3.6, 'SerumElectrolytesCalcium': 9.5,
    'SleepQuality': 3, 'NauseaVomiting': 1, 'CholesterolTriglycerides': 150
}]

X_new = pd.DataFrame(new_patients)[selected_features]

# ------------------ Preprocess (scale) ------------------ #
import numpy as np
X_new_scaled = pd.DataFrame(scaler.transform(X_new), columns=X_new.columns)


# ------------------ Run SHAP ------------------ #
explainer = shap.Explainer(model)
shap_values = explainer(X_new_scaled)

# ------------------ Save SHAP Waterfall Plot ------------------ #
os.makedirs("outputs/xai", exist_ok=True)
shap.plots.waterfall(shap_values[0], max_display=10, show=False)
plt.tight_layout()
plt.savefig("outputs/xai/shap_waterfall_xgb_patient0.png")
plt.close()
print("SHAP waterfall plot saved: outputs/xai/shap_waterfall_xgb_patient0.png")

# ------------------ Feature Descriptions ------------------ #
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


# ------------------ Save Patient-Friendly Table ------------------ #
impact_direction = ['↑ Increases Risk' if val > 0 else '↓ Reduces Risk' for val in shap_values.values[0]]
explanation_df = pd.DataFrame({
    "Feature": selected_features,
    "Patient Value": X_new.iloc[0].values,
    "Risk Impact": impact_direction,
    "SHAP Value": shap_values.values[0]
}).sort_values("SHAP Value", key=abs, ascending=False)

# Add medical explanation
explanation_df["Why it matters"] = explanation_df["Feature"].map(feature_descriptions)

explanation_df.to_csv("outputs/xai/shap_explanation_table.csv", index=False)
print("SHAP explanation table saved: outputs/xai/shap_explanation_table.csv")

# ------------------ Generate Natural Language Summary ------------------ #
top_features = explanation_df.head(5)
summary_lines = []
for _, row in top_features.iterrows():
    direction = "increases" if "Increases" in row["Risk Impact"] else "reduces"
    reason = row["Why it matters"] if pd.notna(row["Why it matters"]) else ""
    summary_lines.append(
        f"- {row['Feature']} = {row['Patient Value']} ({direction} risk): {reason}"
    )

summary_text = "The prediction was mainly influenced by:\n" + "\n".join(summary_lines)

# Save explanation text
with open("outputs/xai/shap_natural_explanation.txt", "w", encoding="utf-8") as f:
    f.write(summary_text)

print("Natural explanation saved: outputs/xai/shap_natural_explanation.txt")
