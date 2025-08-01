# 🩺 Chronic Kidney Disease (CKD) Risk Prediction and Lifestyle Recommendation System

This project is part of a final-year research module focused on developing an AI-based decision support tool for the **early detection of Chronic Kidney Disease (CKD)** and providing **personalized lifestyle recommendations** using machine learning and explainable AI techniques (SHAP).

---

## 🔍 Project Overview

- 🔬 Predicts CKD risk using a **stacking ensemble model** (Random Forest as meta-learner)
- 📈 Explains predictions using **SHAP summary and waterfall plots**
- 💡 Provides **custom lifestyle suggestions** based on non-clinical factors
- ⚙️ Implements a full pipeline for prediction, explanation, and recommendation

---

## 🗂️ Folder Structure

CKD_Prediction/
├── datasets/ # Preprocessed dataset (with selected features)
├── outputs/
│ ├── models/ # Trained CKD models
│ ├── recommendation_model/ # Trained lifestyle model
│ ├── plots/ # SHAP plots
│ ├── recommendations/ # Recommendation rule files (CSV)
│ ├── reports/ # PDF/Generated reports (optional)
│ ├── xai/ # SHAP explanation values
│ └── predictions.csv # Output prediction results
├── *.py # Modular Python scripts (detailed below)
├── .gitignore # Git ignore rules
├── requirements.txt # Python dependencies
└── README.md # Project overview


---

## 🧪 Key Modules

- `CKD_Preprocessing.py` – Preprocessing of raw data (missing values, scaling, feature selection)
- `CKD_ModelTraining.py` – Model training for SVM, Random Forest, XGBoost, LightGBM + stacking
- `CKD_Prediction.py` – Patient-level prediction logic using trained model
- `CKD_XAI_Explainability.py` – SHAP summary and waterfall plot generation
- `CKD_RecommendationModel.py` – Trains lifestyle-focused model
- `CKD_Recommendation_generator.py` – Generates personalized lifestyle suggestions using SHAP
- `5mainPipeline.py` – Integrates full pipeline (prediction → SHAP → recommendations)
- `PDF_report.py` – Converts results into a PDF report (optional)

---

## 📊 Sample Output

CKD Prediction Result
Predicted Probability: 0.6842
Risk Category: CKD At Risk

Top Influencing Features:

SerumCreatinine – significantly increased risk

GFR – lower value increased risk

DietQuality – poor score contributed to risk

Lifestyle Suggestions:

Reduce sodium intake

Improve dietary quality

Increase physical activity


Plots generated:
- `outputs/plots/shap_summary_global.png`
- `outputs/plots/shap_waterfall_patient.png`

---

## 📚 Dataset

- **Source**: [Kaggle – Chronic Kidney Disease Dataset](https://www.kaggle.com/datasets/rabieelkharoua/chronic-kidney-disease-dataset-analysis)
- Features include: clinical lab results, symptoms, and behavioral/lifestyle factors
- Data was cleaned, normalized, and balanced using synthetic techniques (noise-based generation + redundant positive removal)

---

## ⚙️ How to Run

1. **Clone this repository**
   ```bash
   git clone https://github.com/yourusername/ckd-prediction.git
   cd ckd-prediction

Install dependencies
pip install -r requirements.txt

Run the full pipeline
python 5mainPipeline.py

💡 Tools & Libraries Used
Python 3.9+

Scikit-learn

XGBoost / LightGBM

SHAP

Pandas, NumPy, Matplotlib

Joblib (for model persistence)

🛡️ Disclaimer
⚠️ This project is for academic and research purposes only.
It is not clinically validated and should not be used for real-world medical decisions without further testing and regulatory approval.

