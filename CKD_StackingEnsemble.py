import pandas as pd
from numpy import argmax
import matplotlib.pyplot as plt
import joblib
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    roc_auc_score, roc_curve
)
from imblearn.over_sampling import SMOTE

# ------------------ Load Dataset and Features ------------------ #
df = pd.read_csv("datasets/preprocessed_dataset.csv")
selected_features = pd.read_csv("datasets/selected_features.csv")['Feature'].tolist()
if 'id' in selected_features:
    selected_features.remove('id')

X = df[selected_features]
y = df['Diagnosis']

# ------------------ Train-Test Split ------------------ #
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# ------------------ Apply SMOTE ------------------ #
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

# ------------------ Standard Scaling ------------------ #
scaler = StandardScaler()
X_train_bal_scaled = scaler.fit_transform(X_train_bal)
X_test_scaled = scaler.transform(X_test)

# ------------------ Base Models ------------------ #
rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
lgb = LGBMClassifier()
svm = SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42)

# ------------------ Stacking Ensemble ------------------ #
base_learners = [
    ('rf', rf),
    ('xgb', xgb),
    ('lgb', lgb),
    ('svm', svm)
]

meta_model = RandomForestClassifier(n_estimators=100, random_state=42)

stacking_model = StackingClassifier(
    estimators=base_learners,
    final_estimator=meta_model,
    passthrough=True,
    cv=5
)

# ------------------ Train & Evaluate ------------------ #
stacking_model.fit(X_train_bal_scaled, y_train_bal)
y_proba_stack = stacking_model.predict_proba(X_test_scaled)[:, 1]
threshold = 0.5
y_pred_thresh = (y_proba_stack >= threshold).astype(int)

print("\n STACKING ENSEMBLE (RandomForest Meta-model)")
print(f"Threshold: {threshold}")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_thresh))
print("Classification Report:")
print(classification_report(y_test, y_pred_thresh))
print(f"Accuracy: {accuracy_score(y_test, y_pred_thresh):.4f}")
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba_stack):.4f}")

# ------------------ ROC Curve ------------------ #
fpr, tpr, _ = roc_curve(y_test, y_proba_stack)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'Stacking (AUC = {roc_auc_score(y_test, y_proba_stack):.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Stacking Ensemble')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("outputs/plots/roc_stacking_model_rf_meta.png")
plt.show()

# ------------------ Save Model ------------------ #
joblib.dump(stacking_model, "outputs/models/stacking_model_rf_meta.pkl")

# Get ROC curve values
fpr, tpr, thresholds = roc_curve(y_test, y_proba_stack)

# # Compute Youden's J statistic
# j_scores = tpr - fpr
# best_index = argmax(j_scores)
# best_threshold = thresholds[best_index]
#
# print(f"Optimal Threshold from ROC (Youden's J): {best_threshold:.2f}")
#
# import matplotlib.pyplot as plt
# from sklearn.metrics import roc_curve
#
# fpr, tpr, thresholds = roc_curve(y_test, y_proba_stack)
# youden_j = tpr - fpr
#
# plt.figure(figsize=(8, 6))
# plt.plot(thresholds, tpr, label='Sensitivity', color='green')
# plt.plot(thresholds, 1 - fpr, label='Specificity', color='blue')
# plt.axvline(0.4, color='grey', linestyle='--', label='Threshold = 0.4')
# plt.axvline(0.55, color='red', linestyle='--', label='Youden\'s J = 0.55')
# plt.axvline(0.7, color='grey', linestyle='--', label='Threshold = 0.7')
# plt.xlabel('Threshold')
# plt.ylabel('Rate')
# plt.title('Sensitivity and Specificity vs. Threshold')
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.savefig("outputs/plots/threshold_sens_spec_curve.png")
# plt.show()
