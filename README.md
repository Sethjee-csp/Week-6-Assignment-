# Week 6 Assignment - Interpreting Complex Models in Healthcare

## Project Overview
This project implements a comprehensive interpretability analysis for healthcare risk prediction models. The goal is to make complex machine learning models transparent and actionable for clinical stakeholders without deep ML expertise.

## Dataset Source
**Heart Disease Dataset**
- **Description:** Contains 918 patient records with 11 clinical features predicting heart disease presence
- **Target Variable:** HeartDisease (binary: 0 = No disease, 1 = Disease)
- **Features Include:** Age, Sex, Chest Pain Type, Resting Blood Pressure, Cholesterol, Fasting Blood Sugar, Resting ECG, Maximum Heart Rate, Exercise-Induced Angina, Oldpeak (ST depression), ST Slope


## How to Run

### Complete Analysis Pipeline
```bash
python src/main.py
```

This will execute all steps:
1. Load and explore the heart disease dataset
2. Train a Gradient Boosting model with preprocessing pipeline
3. Evaluate model performance (accuracy, precision, recall, ROC-AUC)
4. Generate interpretability visualizations
5. Produce stakeholder-ready insights

### Output
- **Console:** Detailed metrics and statistics
- **figures/ directory:** All visualization plots (9 images)
- **model_pipeline.pkl:** Saved trained model

## Methods and Techniques

### 1. Data Preprocessing
- **Pipeline Architecture:** scikit-learn Pipeline with ColumnTransformer
- **Numerical Features:** StandardScaler normalization
- **Categorical Features:** OneHotEncoder with drop='first' to avoid multicollinearity
- **Train-Test Split:** 80/20 stratified split (random_state=42)
- **Leakage Prevention:** All transformations fit only on training data

### 2. Model Training
- **Algorithm:** HistGradientBoostingClassifier (scikit-learn's gradient boosting)
- **Hyperparameters:** 
  - max_iter=100
  - learning_rate=0.1
  - max_depth=5
  - random_state=42
- **Rationale:** Gradient boosting provides excellent performance on tabular healthcare data while offering built-in feature importance

### 3. Interpretability Techniques

#### A. Permutation Feature Importance
- **Method:** sklearn.inspection.permutation_importance on held-out test set
- **Key Findings:**
  - ST_Slope is the most important predictor (importance: 0.108)
  - ChestPainType, Sex, and Cholesterol are also significant
  - Age shows moderate importance despite clinical expectations
- **Advantages:** Model-agnostic, reliable on unseen data
- **Limitations:** Features with high correlation may have deflated importance

#### B. Partial Dependence Plots (PDP)
- **Method:** sklearn.inspection.PartialDependenceDisplay.from_estimator
- **Features Analyzed:** Age, Oldpeak (ST depression), MaxHR
- **Key Insights:**
  - **Age:** Risk increases gradually after age 50, with acceleration beyond 60
  - **Oldpeak:** Sharp risk increase when ST depression exceeds 1.5
  - **MaxHR:** Lower maximum heart rates (< 120 bpm) associated with higher risk
- **Clinical Actionability:** Clear thresholds identified for risk stratification

#### C. Individual Conditional Expectation (ICE) Plots
- **Purpose:** Reveal patient-level heterogeneity behind average PDP trends
- **Features:** Age and Oldpeak with ICE overlays
- **Finding:** Substantial variation in individual risk trajectories, indicating model doesn't apply uniformly to all patients

#### D. Two-Dimensional PDP
- **Feature Pair:** Age × Oldpeak interaction
- **Insight:** Combined effect shows highest risk in older patients with elevated ST depression

#### E. Correlation Analysis
- **Method:** Pearson correlation heatmap of numerical features
- **Purpose:** Identify multicollinearity that might affect importance estimates
- **Finding:** Most features show low-to-moderate correlation, validating importance rankings

### 4. Model Evaluation

#### Performance Metrics (Test Set)
- **Accuracy:** 85.87%
- **Precision (macro):** 85.67%
- **Recall (macro):** 85.82%
- **F1-Score (macro):** 85.73%
- **ROC-AUC:** 92.53%

#### Clinical Metrics
- **Sensitivity (Recall):** 86.3% - Correctly identifies 86.3% of heart disease cases
- **Specificity:** 85.4% - Correctly identifies 85.4% of healthy patients
- **Positive Predictive Value (PPV):** 88.0% - When model predicts disease, it's correct 88% of the time

#### Model Diagnostics
- **Overfitting:** Some overfitting detected (training AUC: 99.88%, test AUC: 92.53%, difference: 7.35%)
- **Calibration:** Poor calibration (mean error: 0.144), suggesting probabilities need recalibration before clinical use
- **Recommendation:** Apply CalibratedClassifierCV for probability estimates

## Key Findings Summary

### Clinical Actionability
1. **Primary Risk Driver:** ST_Slope (ECG finding during exercise) is the strongest predictor
2. **Age Thresholds:** Elevated risk begins around age 50, accelerates after 60
3. **ST Depression:** Values exceeding 1.5 indicate substantially higher risk
4. **Chest Pain Patterns:** Certain chest pain types strongly correlate with disease
5. **Patient Heterogeneity:** Individual risk curves vary significantly - model should not be applied uniformly

### Model Reliability
- **Strengths:** High sensitivity (86.3%) minimizes missed diagnoses; strong discriminative ability (ROC-AUC: 92.53%)
- **Limitations:** Probability estimates poorly calibrated; some overfitting present; interpretation limited by feature correlations

### Next Steps for Clinical Deployment
1. **Calibration:** Implement probability calibration (Platt scaling or isotonic regression)
2. **External Validation:** Test on independent patient cohort from different institution
3. **Cohort Stratification:** Generate separate PDPs for patient subgroups (age bands, sex, comorbidities)
4. **Advanced Interpretability:** Consider ALE plots to handle feature correlations more robustly
5. **Clinical Integration:** Embed model in EHR workflow with clear alert thresholds and decision support guidance

## Challenges Addressed

### Why Clinical Interpretability is Hard
1. **Correlated Features:** Blood pressure, cholesterol, and age are interconnected, making individual attribution difficult
2. **Nonlinearity:** Complex, non-monotonic relationships between features and outcomes
3. **Class Imbalance:** Moderate imbalance (55% disease vs 45% healthy) can bias predictions
4. **Calibration Issues:** Predicted probabilities don't match actual event rates
5. **Distribution Shift:** Model trained on one population may not generalize to others

### Constraints and Safeguards
- **De-identification:** Dataset contains no personally identifiable information
- **Sensitive Attributes:** Sex is included as a legitimate clinical variable, not for discrimination
- **Leakage Prevention:** Strict train-test separation with pipeline-based preprocessing
- **Proxy Avoidance:** No use of zip codes, names, or other demographic proxies

## Limitations and Caveats

1. **Sample Size:** 918 patients is modest; larger datasets would improve generalization
2. **Data Quality:** Some zero values in Cholesterol and RestingBP suggest measurement errors or missing data
3. **Feature Correlation:** PDP interpretations assume feature independence, which doesn't fully hold
4. **Temporal Validity:** Dataset is cross-sectional; longitudinal data would better capture disease progression
5. **Population Specificity:** Model trained on specific demographics may not transfer to different populations
6. **Probability Calibration:** Current probabilities should not be used directly for risk scoring

