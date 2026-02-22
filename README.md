# 🍷 Red Wine Quality Prediction

> A showcase-grade ML project — **10 models**, **3 classification paradigms**, **SMOTE balancing**, **SHAP explainability**, **Stacking Ensembles**, **Neural Network**, **Hyperparameter Tuning**, **Learning Curves**, and a **Streamlit Web App** — all from 11 physicochemical properties.

---

## 📌 Problem Statement

Wine quality assessment traditionally relies on subjective expert evaluation. This project uses machine learning to **objectively predict red wine quality** from 11 measurable physicochemical attributes — tackling the problem as:

| Approach | Goal | Models |
|----------|------|--------|
| **Regression** | Predict quality on a 0–10 scale | Random Forest, Gradient Boosting |
| **Binary Classification** | Good (≥7) vs Bad (<7) | LR, DT, RF, XGBoost, SVM, MLP, Stacking |
| **Multi-class Classification** | Low / Medium / High | RF, XGBoost |

---

## 📁 Project Structure

```
Red-Wine-Quality-Prediction/
├── README.md
└── Red Wine Quality Prediction/
    ├── wine.csv                    # UCI dataset (1,599 samples)
    ├── wine_quality_analysis.py    # Full analysis pipeline (~980 lines)
    ├── app.py                      # Streamlit web app
    ├── test_pipeline.py            # pytest unit tests (20+ tests)
    ├── Wine Quality Analysis.ipynb # Original notebook (reference)
    ├── outputs/                    # 16 auto-generated plots
    │   ├── 01–06: EDA plots
    │   ├── 07–08: Regression results  
    │   ├── 09–10: Confusion matrices & ROC curves
    │   ├── 11:    Model comparison chart
    │   ├── 12:    Learning curves
    │   ├── 13:    SHAP summary + bar plots
    │   ├── 14:    Precision-recall curves
    │   └── 15:    Multi-class confusion matrices
    └── saved_models/               # Exported models (joblib)
        ├── best_regressor.joblib
        ├── best_classifier.joblib
        ├── scaler.joblib
        └── feature_names.joblib
```

## 📊 Dataset

**Source:** [UCI Machine Learning Repository — Wine Quality](https://archive.ics.uci.edu/ml/datasets/wine+quality)

| Property | Details |
|----------|---------|
| Samples | 1,599 |
| Features | 11 physicochemical + 4 engineered = **15 total** |
| Target | `quality` (score 0–10) |

**Engineered Features:**
- `acidity_ratio` = fixed / volatile acidity
- `sulfur_ratio` = free / total SO₂
- `alcohol_sulphates` = alcohol × sulphates
- `acid_balance` = citric acid − volatile acidity

---

## 🚀 Quick Start

### Prerequisites
```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost imbalanced-learn shap joblib streamlit
```

### Run Analysis
```bash
cd "Red Wine Quality Prediction"
python wine_quality_analysis.py
```
→ Generates 16 plots + 4 model files + full terminal report

### Run Streamlit App
```bash
streamlit run app.py
```
→ Interactive web UI with sliders, predictions, and SHAP explanations

### Run Tests
```bash
pytest test_pipeline.py -v
```
→ 20+ tests covering data, features, models, and outputs

### Load a Saved Model
```python
import joblib
model = joblib.load("saved_models/best_classifier.joblib")
scaler = joblib.load("saved_models/scaler.joblib")
features = joblib.load("saved_models/feature_names.joblib")

X_new_scaled = scaler.transform(X_new[features])
predictions = model.predict(X_new_scaled)
```

---

## 🔬 Analysis Pipeline

### 1. EDA (6 plots)
Distribution histograms (KDE), correlation heatmap, violin plots, box plots, pair plots

### 2. Preprocessing
- IQR outlier capping → Feature engineering (4 features) → StandardScaler → SMOTE (1:6 → 1:1)

### 3. Regression Results

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| **Random Forest** | 0.424 | 0.537 | **0.530** |
| Gradient Boosting | 0.441 | 0.566 | 0.478 |

### 4. Binary Classification (SMOTE, 8 models)

| Model | Accuracy | Recall | F1 | AUC |
|-------|----------|--------|-----|-----|
| Logistic Regression | 81.25% | 0.894 | 0.583 | 0.895 |
| Decision Tree | 86.56% | 0.745 | 0.620 | 0.861 |
| **Random Forest** | **91.88%** | **0.872** | **0.759** | **0.957** |
| XGBoost | 90.31% | 0.745 | 0.693 | 0.945 |
| SVM (RBF) | 84.69% | 0.809 | 0.608 | 0.922 |
| MLP Neural Network | — | — | — | — |
| Stacking Ensemble | — | — | — | — |
| RF (Tuned) | 91.25% | 0.809 | 0.731 | 0.963 |

### 5. Multi-class (Low / Medium / High)
3-tier segmentation using RF and XGBoost with SMOTE-balanced training

### 6. Advanced Features
- ✅ **SHAP Explainability** — Beeswarm + bar plots showing per-feature impact
- ✅ **Hyperparameter Tuning** — RandomizedSearchCV (40 × 5-fold)
- ✅ **Learning Curves** — Bias/variance analysis
- ✅ **Precision-Recall Curves** — Better than ROC for imbalanced data
- ✅ **Stacking Ensemble** — Meta-learner combining LR + DT + SVM → RF
- ✅ **MLP Neural Network** — 2-layer (64→32) with early stopping
- ✅ **Model Export** — joblib saves for production deployment
- ✅ **Streamlit Web App** — Interactive predictions with SHAP

---

## 💡 Key Findings

### Top Quality Drivers (SHAP + Feature Importance)
1. **Alcohol** — Strongest positive predictor
2. **Sulphates** — Positive influence
3. **Volatile Acidity** — Strong negative impact
4. **alcohol_sulphates** (engineered) — Interaction effect
5. **acidity_ratio** (engineered) — Chemical balance indicator

### Business Recommendations
- 🎯 Target alcohol 11–13% for premium wines
- ⚠️ Keep volatile acidity < 0.4 g/L
- ⚖️ SMOTE is critical — boosts recall from 55% → 87%
- 📊 Use multi-class model for 3-tier pricing
- 🔬 SHAP provides per-wine production feedback

---

## 🛠 Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.8+ |
| Data | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| ML | Scikit-learn, XGBoost |
| Explainability | SHAP |
| Resampling | imbalanced-learn (SMOTE) |
| Model Export | joblib |
| Web App | Streamlit |
| Testing | pytest |
| Models | RF, GB, XGBoost, SVM, LR, DT, MLP, Stacking |

---

## 📝 License

Educational project. Dataset: [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/wine+quality).
