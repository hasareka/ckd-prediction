import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

# ------------------ Load Dataset ------------------ #
df = pd.read_csv("datasets/preprocessed_dataset.csv")

# ------------------ Lifestyle Feature Set ------------------ #
lifestyle_features = [
    'Age', 'Gender', 'BMI', 'Smoking', 'AlcoholConsumption', 'PhysicalActivity',
    'DietQuality', 'SleepQuality', 'FamilyHistoryKidneyDisease', 'FamilyHistoryHypertension',
    'FamilyHistoryDiabetes', 'PreviousAcuteKidneyInjury', 'UrinaryTractInfections',
    'ACEInhibitors', 'Diuretics', 'NSAIDsUse', 'Statins', 'AntidiabeticMedications',
    'Edema', 'FatigueLevels', 'NauseaVomiting', 'MuscleCramps', 'Itching',
    'QualityOfLifeScore', 'HeavyMetalsExposure', 'OccupationalExposureChemicals',
    'WaterQuality', 'MedicalCheckupsFrequency', 'MedicationAdherence', 'HealthLiteracy'
]

X = df[lifestyle_features]
y = df["Diagnosis"]

# ------------------ Train-Test Split ------------------ #
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------ Standardization ------------------ #
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------ Train Random Forest Model ------------------ #
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# ------------------ Save Model and Scaler ------------------ #
os.makedirs("outputs/recommendation_model", exist_ok=True)
joblib.dump(model, "outputs/recommendation_model/lifestyle_model.pkl")
joblib.dump(scaler, "outputs/recommendation_model/lifestyle_scaler.pkl")

# ------------------ Evaluate ------------------ #
y_pred = model.predict(X_test_scaled)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
