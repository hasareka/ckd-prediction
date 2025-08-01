import pandas as pd

# ------------------ Load Recommendation Table ------------------ #
rec_df = pd.read_csv("datasets/improved_lifestyle_recommendations.csv")

# Ensure SHAPImpact is numeric
rec_df["SHAPImpact"] = pd.to_numeric(rec_df["SHAPImpact"], errors="coerce").fillna(0.0)

# ------------------ Sample Patient Input ------------------ #
patient_input = {
    'Age': 52, 'Gender': 1, 'BMI': 29, 'Smoking': 1, 'AlcoholConsumption': 1,
    'PhysicalActivity': 1, 'DietQuality': 2, 'SleepQuality': 2, 'FamilyHistoryKidneyDisease': 1,
    'FamilyHistoryHypertension': 1, 'FamilyHistoryDiabetes': 1, 'PreviousAcuteKidneyInjury': 0,
    'UrinaryTractInfections': 1, 'ACEInhibitors': 1, 'Diuretics': 0, 'NSAIDsUse': 1,
    'Statins': 1, 'AntidiabeticMedications': 1, 'Edema': 1, 'FatigueLevels': 2,
    'NauseaVomiting': 1, 'MuscleCramps': 1, 'Itching': 1, 'QualityOfLifeScore': 5,
    'HeavyMetalsExposure': 1, 'OccupationalExposureChemicals': 0, 'WaterQuality': 2,
    'MedicalCheckupsFrequency': 1, 'MedicationAdherence': 2, 'HealthLiteracy': 2
}

# ------------------ Recommendation Matching Logic ------------------ #
def evaluate_condition(condition, value):
    try:
        if ">=" in condition:
            return value >= float(condition.replace(">=", ""))
        elif "<=" in condition:
            return value <= float(condition.replace("<=", ""))
        elif ">" in condition:
            return value > float(condition.replace(">", ""))
        elif "<" in condition:
            return value < float(condition.replace("<", ""))
        elif str(condition).strip() == str(value).strip():
            return True
    except:
        return False
    return False

def generate_recommendations(patient_input, top_n=5):
    matched_recommendations = []

    for feature, value in patient_input.items():
        sub_df = rec_df[rec_df["Feature"] == feature]

        for _, row in sub_df.iterrows():
            condition = row["ValueCondition"]
            if evaluate_condition(condition, value):
                impact = str(row["SHAPImpact"]).strip().lower()
                matched_recommendations.append({
                    "Feature": feature,
                    "Value": value,
                    "SHAPImpact": "increases" if impact == "increase" else "reduces",
                    "Recommendation": row["Recommendation"]
                })
                break  # First match only

    return matched_recommendations[:top_n]


# ------------------ Generate and Print Recommendations ------------------ #
recommendations = generate_recommendations(patient_input)

print("\n📋 Top Lifestyle-Based Recommendations:\n")
for rec in recommendations:
    print(f"{rec['Feature']} = {rec['Value']} — Risk Impact: {rec['SHAPImpact']}")
    print(f"Recommendation: {rec['Recommendation']}\n")
