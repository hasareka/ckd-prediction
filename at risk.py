import pandas as pd
import joblib

# Load dataset, model, and scaler
df = pd.read_csv("datasets/preprocessed_dataset.csv")
selected_features = pd.read_csv("datasets/selected_features.csv")['Feature'].tolist()
if 'id' in selected_features:
    selected_features.remove('id')

X = df[selected_features]

model = joblib.load("outputs/models/stacking_model_rf_meta.pkl")
scaler = joblib.load("outputs/models/standard_scaler.pkl")

# Scale the input
X_scaled = scaler.transform(X)

# Predict probabilities
probas = model.predict_proba(X_scaled)[:, 1]

# Find 'at risk' patients (probability between 0.4 and 0.7)
at_risk_indices = (probas >= 0.4) & (probas < 0.7)
at_risk_patients = df[at_risk_indices]

# Show one example
sample = at_risk_patients.iloc[0][selected_features].to_dict()
print("\nSample At Risk Patient Input:\n")
print(sample)

# Optional: Show probability
sample_scaled = scaler.transform(pd.DataFrame([sample]))
proba = model.predict_proba(sample_scaled)[:, 1][0]
print(f"\nPredicted Probability: {proba:.2f}")
