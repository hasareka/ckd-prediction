import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt
import numpy as np

# ------------------ Load Model, Scaler, Data ------------------ #
model = joblib.load("outputs/models/lightgbm_model.pkl")  # Or use random_forest_model.pkl
scaler = joblib.load("outputs/models/standard_scaler.pkl")
selected_features = pd.read_csv("datasets/selected_features.csv")['Feature'].tolist()
df = pd.read_csv("datasets/preprocessed_dataset.csv")

# ------------------ Prepare Data ------------------ #
X = df[selected_features]
X_scaled = scaler.transform(X)

# ------------------ Initialize SHAP ------------------ #
explainer = shap.Explainer(model, X_scaled)
shap_values = explainer(X_scaled)

# ------------------ Save Summary Plot ------------------ #
plt.figure()
shap.summary_plot(shap_values, features=X, feature_names=selected_features, show=False)
plt.tight_layout()
plt.savefig("outputs/plots/shap_summary.png")
plt.close()
print("SHAP summary plot saved.")

# ------------------ Explain Single Prediction ------------------ #
index = 0  # Change this to explain a different row

# Waterfall Plot
plt.figure()
shap.plots.waterfall(shap_values[index], show=False)
plt.tight_layout()
plt.savefig(f"outputs/plots/shap_waterfall_idx_{index}.png")
plt.close()
print(f"SHAP waterfall plot saved for index {index}")

# ------------------ Patient-Friendly SHAP Summary ------------------ #
# Get prediction probability
prob = model.predict_proba(X_scaled)[index][1]


# Extract top 3 contributing features
shap_vals = shap_values[index].values
impact_order = np.argsort(np.abs(shap_vals))[::-1]
top_features = [selected_features[i] for i in impact_order[:3]]

# Print explanation

print("Top factors contributing to this prediction:")

for i, feat in enumerate(top_features, 1):
    print(f"{i}. {feat} — significantly influenced the result.")

