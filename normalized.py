import pandas as pd
import joblib

# Load your trained scaler
scaler = joblib.load("outputs/models/standard_scaler.pkl")

# Use only the features the scaler was trained on
expected_features = scaler.feature_names_in_.tolist()

# Full patient input (normalized values)
patient_input = {
    'Age': 74, 'Gender': 1.0,
    'SerumCreatinine': 0.2744074087924628, 'GFR': 0.6538401064083523,
    'ProteinInUrine': 0.3002963726403319, 'FastingBloodSugar': 0.7621936194868014,
    'Itching': 0.4430849420840588, 'MuscleCramps': 0.6600947551527147,
    'SystolicBP': 0.0224719101123593, 'BUNLevels': 0.4477335822800655,
    'CholesterolHDL': 0.3680745277255224, 'HbA1c': 0.6837865434571628,
    'SerumElectrolytesPotassium': 0.5570120220686787, 'AlcoholConsumption': 0.3558118339676931,
    'SerumElectrolytesSodium': 0.3111472806990676, 'QualityOfLifeScore': 0.0877364390453101,
    'BMI': 0.2707891162725211, 'SleepQuality': 0.2566525987908556,
    'HemoglobinLevels': 0.315654729128312, 'NauseaVomiting': 0.1540097035292561,
    'FatigueLevels': 0.1050040828502757, 'HealthLiteracy': 0.5853462721696581,
    'NSAIDsUse': 0.0995861980312705, 'DietQuality': 0.7560390166459099,
    'MedicationAdherence': 0.3787819765097048, 'PhysicalActivity': 0.2121066584088934,
    'FamilyHistoryKidneyDisease': 0.0, 'FamilyHistoryHypertension': 0.0,
    'FamilyHistoryDiabetes': 0.0, 'PreviousAcuteKidneyInjury': 0.0,
    'Smoking': 1.0, 'WaterQuality': 1.0, 'Edema': 0.0, 'ProteinDiet': 1.0,
    'SodiumIntake': 1.0, 'PotassiumIntake': 1.0, 'PhosphorusIntake': 1.0,
    'Statins': 0.0, 'Diuretics': 0.0, 'MedicalCheckupsFrequency': 0.4571,
    'OccupationalExposureChemicals': 0, 'HeavyMetalsExposure': 0,
    'UrinaryTractInfections': 0, 'ACEInhibitors': 1, 'AntidiabeticMedications': 1,
}

# Filter only the scaler-relevant features
filtered_input = {k: patient_input[k] for k in expected_features}

# Create DataFrame
df_normalized = pd.DataFrame([filtered_input])

# Inverse transform
df_original = pd.DataFrame(
    scaler.inverse_transform(df_normalized),
    columns=expected_features
)

# Print original values
print("\nDe-normalized patient input:\n")
print(df_original.T)
