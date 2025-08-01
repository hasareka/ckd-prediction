import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ------------------ Setup ------------------ #
os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)

# ------------------ Load Dataset ------------------ #
df = pd.read_csv("datasets/preprocessed_dataset.csv")

# ------------------ Target Setup ------------------ #
target_col = 'Diagnosis' if 'Diagnosis' in df.columns else (
    'Diagnosis_Yes' if 'Diagnosis_Yes' in df.columns else None)

if not target_col:
    raise KeyError("❌ Target variable 'Diagnosis' or 'Diagnosis_Yes' not found in dataset!")

y = df[target_col]
X = df.drop(columns=[target_col])

# ------------------ Random Forest for Feature Importance ------------------ #
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X, y)

# ------------------ Get Feature Importance ------------------ #
feature_importances = pd.Series(rf.feature_importances_, index=X.columns)
feature_importances = feature_importances.sort_values(ascending=False)

# ------------------ Save Full Scores ------------------ #
feature_importances.to_csv("outputs/reports/feature_importance_scores.csv")

# ------------------ Plot and Save ------------------ #
plt.figure(figsize=(10, 6))
sns.barplot(x=feature_importances, y=feature_importances.index)
plt.xlabel("Feature Importance Score")
plt.ylabel("Features")
plt.title("Feature Importance from Random Forest")
plt.tight_layout()
plt.savefig("outputs/plots/feature_importance_rf.png")
plt.close()

# ------------------ Select Top Features ------------------ #
threshold = 0.02
selected_features = feature_importances[feature_importances > threshold].index.tolist()

# Save selected feature names
pd.DataFrame({"Feature": selected_features}).to_csv("datasets/selected_features.csv", index=False)

# ------------------ Logging ------------------ #
print("\n✅ Feature Selection Completed!")
print(f"📊 Features above importance threshold ({threshold}): {len(selected_features)}")
print("🔹 Selected Features:", selected_features)
print("📁 Saved to: datasets/selected_features.csv")
print("📁 Full importance scores saved to: outputs/reports/feature_importance_scores.csv")
print("🖼️ Bar plot saved to: outputs/plots/feature_importance_rf.png")
