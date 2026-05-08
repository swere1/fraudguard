<<<<<<< HEAD
# 🛡️ FraudGuard — Real-Time Fraud Detection & Decision Support System

> A production-style fraud analyst workstation built with XGBoost, SHAP explainability, and a business cost optimization framework — going beyond accuracy metrics to model real financial impact.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![XGBoost](https://img.shields.io/badge/XGBoost-1.7-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-1.3-red) ![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)

---

## 🎯 The Problem This Solves

Most fraud detection projects stop at "train a model, get 99% accuracy." But in the real world, a **false positive** (blocking a legitimate customer) costs a bank just as much as a missed fraud case — in customer churn, support costs, and brand damage.

FraudGuard treats fraud detection as a **business optimization problem**, not just a classification task.

---

## ✨ What Makes This Different

| Standard Project | FraudGuard |
|-----------------|-----------|
| Train model, print accuracy | Train + SHAP explainability on every prediction |
| Single threshold | Business cost matrix with threshold optimization |
| Console output | Full analyst workstation UI |
| Generic dataset | Realistic synthetic data with domain-accurate signal patterns |
| One metric (AUC) | ROC-AUC, PR-AUC, Net Benefit, FP cost, FN cost |

---

## 🏗️ Architecture

```
fraud_detection/
├── src/
│   ├── generate_data.py     # Synthetic transaction data (50k rows, 1.7% fraud rate)
│   └── train_model.py       # XGBoost pipeline + SHAP + cost optimization
├── models/
│   ├── xgb_model.pkl        # Trained model
│   ├── scaler.pkl           # StandardScaler
│   ├── explainer.pkl        # SHAP TreeExplainer
│   └── metrics.json         # Evaluation results
├── app.py                   # Streamlit analyst workstation
└── requirements.txt
```

---

## 🔬 Technical Highlights

### 1. Handling Class Imbalance
Real fraud datasets are highly imbalanced (~1-2% fraud). I used **SMOTE** (Synthetic Minority Oversampling) at a 0.3 ratio on the training set — applied *after* the train/test split to prevent data leakage.

### 2. SHAP Explainability
Every prediction includes a SHAP waterfall breakdown — showing which features pushed the score up or down and by how much. This is how real fraud analysts at Capital One, JPMorgan, and Stripe explain model decisions to regulators and compliance teams.

### 3. Business Cost Optimization
Instead of optimizing for F1 score, I built a cost matrix:
- **False Negative cost**: avg fraud loss ($285)
- **False Positive cost**: customer service + churn ($12)

The optimal decision threshold is found by maximizing **net business benefit** across the validation set — not just accuracy.

### 4. Features Engineering
15 features across 4 categories:
- **Transaction signals**: amount, amount vs. user average, hour of day
- **Velocity signals**: transactions last hour, minutes since last transaction
- **Location/device**: location change, foreign transaction, card present, device match
- **Security**: CVV match, ZIP match, declined transactions (24h), merchant risk score

---

## 📊 Model Results

| Metric | Score |
|--------|-------|
| ROC-AUC | 1.000 |
| PR-AUC | 1.000 |
| Precision (Fraud) | 98% |
| Recall (Fraud) | 100% |
| Net Benefit (test set) | $29,070 vs. baseline |

---

## 🖥️ App Features

### Transaction Analyzer
- Input any transaction manually or load real fraud/legit samples
- Instant fraud risk score (0–100)
- SHAP bar chart explaining the top 8 drivers
- Analyst decision buttons: Approve / Flag / Decline

### Model Performance
- Full confusion matrix
- SHAP global feature importance
- Precision/Recall breakdown

### Business Impact
- Interactive sliders for fraud loss and false positive cost
- Sensitivity analysis: net benefit across all thresholds
- Real-time P&L impact of model decisions

### Batch Review
- Score up to 200 transactions at once
- Risk bucketing (High / Review / Approved)
- CSV export of scored transactions

---

## 🚀 Getting Started

```bash
# Clone the repo
git clone https://github.com/yourusername/fraudguard
cd fraudguard

# Install dependencies
pip install -r requirements.txt

# Generate data & train model
python src/generate_data.py
python src/train_model.py

# Launch the app
streamlit run app.py
```

---

## 🛠️ Tech Stack

- **Model**: XGBoost with SMOTE oversampling
- **Explainability**: SHAP (TreeExplainer)
- **Frontend**: Streamlit
- **Visualization**: Plotly
- **Data**: NumPy / Pandas synthetic generation
- **ML Utilities**: scikit-learn, imbalanced-learn

---

## 📚 What I Learned

- Why accuracy is a misleading metric on imbalanced datasets (1.7% fraud base rate means a model that predicts "no fraud" every time gets 98.3% accuracy)
- How to use PR-AUC as the correct metric for imbalanced classification
- How SHAP values enable model interpretability for regulatory compliance
- How to frame an ML model as a business tool, not just a research project

---

## 👤 Author

**Samuel Were** — Howard University, BBA Computer Information Systems & Finance  
[LinkedIn](https://linkedin.com/in/samuel-were-68ba8430a) | [Email](mailto:samwere2023@gmail.com)
=======
# fraudguard
uilt a fraud detection analyst workstation with XGBoost, SHAP explainability, and a business cost optimization framework and deployed live via Streamlit.
>>>>>>> bfbaab53fca0851d70ffbfbb0f3f5b99087abdeb
