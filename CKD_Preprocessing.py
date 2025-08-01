import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import MinMaxScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
import joblib
import numpy as np

# ------------------ Load Dataset ------------------ #
df = pd.read_csv("../CKD2/datasets/original_dataset.csv")

# Save basic info to report
with open("outputs/reports/preprocessing_report.txt", "w", encoding='utf-8') as report:
    report.write(" Dataset Information:\n")
    report.write(str(df.info()) + "\n")

# ------------------ Handle Missing Values ------------------ #
df.fillna(df.median(), inplace=True)
print("\nMissing values handled.")


# ------------------ Drop Unnecessary Columns ------------------ #
if 'id' in df.columns:
    df.drop(columns=['id'], inplace=True)
    print("Dropped 'id' column.")

# ------------------ Separate Feature Types ------------------ #
num_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

# Remove target from num_cols
if 'Diagnosis' in num_cols:
    num_cols.remove('Diagnosis')
# ------------------ Encode Categorical Features ------------------ #
if cat_cols:
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    print("Categorical features encoded.")
else:
    print("No categorical features found.")

# ------------------ Normalize Numerical Features ------------------ #
scaler = MinMaxScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])
print("Numerical features normalized.")

# Save scaler for future use
joblib.dump(scaler, "outputs/models/minmax_scaler.pkl")

# ------------------ Remove 500 Most Similar CKD-Positive Cases ------------------ #
positive_df = df[df['Diagnosis'] == 1]
negative_df = df[df['Diagnosis'] == 0]
features_only = [col for col in df.columns if col != 'Diagnosis']

# Compute distances
distances = pairwise_distances(positive_df[features_only], negative_df[features_only], metric='euclidean')
avg_distances = distances.mean(axis=1)
similar_pos_idx = avg_distances.argsort()[:700]

# Drop those 500 positive cases
df = df.drop(positive_df.iloc[similar_pos_idx].index)
df = df.reset_index(drop=True)

# ------------------ Add 400 Synthetic CKD-Negative Records ------------------ #
NEGATIVE_CLASS_LABEL = 0
NUM_SYNTHETIC_SAMPLES = 600
negatives_df = df[df['Diagnosis'] == NEGATIVE_CLASS_LABEL]
synthetic_negatives = negatives_df.sample(n=NUM_SYNTHETIC_SAMPLES, replace=True, random_state=42).copy()

# Detect binary columns (0 and 1 only)
binary_cols = [col for col in features_only if df[col].dropna().isin([0, 1]).all()]
noise_cols = [col for col in features_only if col not in binary_cols]

# Add small noise only to non-binary numerical columns
for col in noise_cols:
    noise = np.random.normal(loc=0, scale=0.005, size=NUM_SYNTHETIC_SAMPLES)
    synthetic_negatives[col] = synthetic_negatives[col] + noise

#  Clip noise columns only
synthetic_negatives[noise_cols] = synthetic_negatives[noise_cols].clip(
    lower=df[noise_cols].min(), upper=df[noise_cols].max(), axis=1
)

# Ensure diagnosis label is 0
synthetic_negatives["Diagnosis"] = 0

#  Add to main dataframe
df = pd.concat([df, synthetic_negatives], ignore_index=True)
print(" Added 400 synthetic CKD-negative records.")

# ------------------ Class Balance Report ------------------ #
class_distribution = df['Diagnosis'].value_counts(normalize=True)
print("\nDiagnosis Class Distribution:\n", class_distribution)

# ------------------ Remove Multicollinearity ------------------ #
vif_data = pd.DataFrame()
vif_data["Feature"] = num_cols
vif_data["VIF"] = [variance_inflation_factor(df[num_cols].values, i) for i in range(len(num_cols))]
high_vif_features = vif_data[vif_data["VIF"] > 10]["Feature"].tolist()

if high_vif_features:
    df.drop(columns=high_vif_features, inplace=True)
    print(f"Dropped features due to high VIF: {high_vif_features}")
else:
    print("No multicollinear features found.")



# ------------------ Save Preprocessing Report ------------------ #
with open("outputs/reports/preprocessing_report.txt", "a", encoding='utf-8') as report:
    report.write("\n Missing values filled using median.\n")
    report.write(" 'id' column dropped.\n")
    report.write(" Numerical features normalized.\n")
    report.write(f" Class distribution:\n{class_distribution}\n")
    if high_vif_features:
        report.write(f" Dropped multicollinear features: {high_vif_features}\n")
    else:
        report.write(" No multicollinear features (VIF < 10).\n")

# ------------------ Correlation Heatmap ------------------ #
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=False, cmap="coolwarm", linewidths=0.5)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/plots/heatmap_correlation.png")
plt.close()
print("Correlation heatmap saved (outputs/plots/heatmap_correlation.png).")

# # ------------------ Sort CKD-Positive Records First ------------------ #
# df = df.sort_values(by='Diagnosis', ascending=False).reset_index(drop=True)

# ------------------ Save Cleaned Dataset ------------------ #
df.to_csv("datasets/preprocessed_dataset.csv", index=False)
print("\nPreprocessing complete! Cleaned dataset saved.")
