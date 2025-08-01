import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import lightgbm as lgb

# ------------------ Setup Output Folders ------------------ #
os.makedirs("outputs/models", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)
os.makedirs("outputs/plots", exist_ok=True)

# ------------------ Load Data ------------------ #
df = pd.read_csv("datasets/preprocessed_dataset.csv")
selected_features = pd.read_csv("datasets/selected_features.csv")['Feature'].tolist()
if 'id' in selected_features:
    selected_features.remove('id')

X = df[selected_features]
y = df['Diagnosis']

# ------------------ Train-Test Split ------------------ #
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# ------------------ Handle Imbalance (SMOTE) ------------------ #
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

# ------------------ Standardize Data ------------------ #
scaler = StandardScaler()
X_train_bal_scaled = scaler.fit_transform(X_train_bal)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, "outputs/models/standard_scaler.pkl")

# ------------------ Define Models ------------------ #
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
    "SVM": SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(),
    "Naive Bayes": GaussianNB(),
    "LightGBM": lgb.LGBMClassifier()
}
# ------------------ Train and Evaluate Models ------------------ #
pred_probs = {}
results = []

for name, model in models.items():
    print(f"\n{name.upper()}")

    # Use scaled data for models that need it
    if name in ["SVM", "KNN", "Logistic Regression", "Naive Bayes"]:
        model.fit(X_train_bal_scaled, y_train_bal)
        X_eval = X_test_scaled
    else:
        model.fit(X_train_bal, y_train_bal)
        X_eval = X_test

    y_pred = model.predict(X_eval)
    acc = accuracy_score(y_test, y_pred)

    print("\nDefault Threshold (0.5)")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print(f"Accuracy: {acc:.4f}")

    # Save model
    joblib.dump(model, f"outputs/models/{name.lower().replace(' ', '_')}_model.pkl")

    # Save report
    with open(f"outputs/reports/{name.lower().replace(' ', '_')}_report.txt", "w", encoding="utf-8") as f:
        f.write(f"{name.upper()} REPORT\n")
        f.write("Confusion Matrix:\n")
        f.write(str(confusion_matrix(y_test, y_pred)) + "\n\n")
        f.write("Classification Report:\n")
        f.write(classification_report(y_test, y_pred))
        f.write(f"\nAccuracy: {acc:.4f}\n")

    # Collect probabilities for ROC curve
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_eval)[:, 1]
        pred_probs[name] = y_proba

    results.append({"Model": name, "Accuracy": acc})

# ------------------ Plot ROC Curves ------------------ #
plt.figure(figsize=(10, 8))
for name, probs in pred_probs.items():
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")

plt.plot([0, 1], [0, 1], 'k--')
plt.title("ROC Curves for CKD Classifiers")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig("outputs/plots/roc_all_models_extended.png")
plt.close()

from sklearn.metrics import roc_auc_score

# Compute ROC-AUC if model supports probability
roc_auc = None
if hasattr(model, "predict_proba"):
    y_proba = model.predict_proba(X_eval)[:, 1]
    roc_auc = roc_auc_score(y_test, y_proba)
    pred_probs[name] = y_proba
    print(f"ROC-AUC Score: {roc_auc:.4f}")
else:
    print("ROC-AUC Score: Not available for this model")

# ------------------ Print Class Counts ------------------ #
print("\nClass Distribution:")
print("Before SMOTE:", y_train.value_counts().to_dict())
print("After SMOTE:", y_train_bal.value_counts().to_dict())

# ------------------ Display Accuracy Table ------------------ #
results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)
print("\nModel Accuracies:")
print(results_df)

