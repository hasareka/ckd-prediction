import pandas as pd
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import os

# Load the full dataset with all columns
df = pd.read_csv("datasets/preprocessed_dataset.csv")

# Define lifestyle and environmental features for recommendation model
recommendation_features = [
    'Age', 'Gender', 'BMI', 'Smoking', 'AlcoholConsumption', 'PhysicalActivity',
    'DietQuality', 'SleepQuality', 'FamilyHistoryKidneyDisease', 'FamilyHistoryHypertension',
    'FamilyHistoryDiabetes', 'PreviousAcuteKidneyInjury', 'UrinaryTractInfections',
    'ACEInhibitors', 'Diuretics', 'NSAIDsUse', 'Statins', 'AntidiabeticMedications',
    'Edema', 'FatigueLevels', 'NauseaVomiting', 'MuscleCramps', 'Itching',
    'QualityOfLifeScore', 'HeavyMetalsExposure', 'OccupationalExposureChemicals',
    'WaterQuality', 'MedicalCheckupsFrequency', 'MedicationAdherence', 'HealthLiteracy'
]

# Include target
recommendation_df = df[recommendation_features + ['Diagnosis']]

os.makedirs("datasets", exist_ok=True)
recommendation_df.to_csv("datasets/recommendation_dataset.csv", index=False)

# Load dataset
df = pd.read_csv("datasets/recommendation_dataset.csv")

# Split features and target
X = df.drop("Diagnosis", axis=1)
y = df["Diagnosis"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Preprocess (scale numeric values)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train_scaled, y_train)

# Save model and scaler
os.makedirs("outputs/recommendation_model", exist_ok=True)
joblib.dump(model, "outputs/recommendation_model/recommendation_model.pkl")
joblib.dump(scaler, "outputs/recommendation_model/recommendation_scaler.pkl")

# Evaluate
y_pred = model.predict(X_test_scaled)
report = classification_report(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)

print("Model Evaluation Metrics:")
print(report)
print(f"Accuracy: {accuracy:.4f}")

