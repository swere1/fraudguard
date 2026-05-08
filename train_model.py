import pandas as pd
import numpy as np
import pickle
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, average_precision_score,
                              precision_recall_curve)
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import shap
import warnings
warnings.filterwarnings("ignore")

FEATURE_COLS = [
    'hour_of_day', 'transaction_amount', 'avg_user_amount',
    'amount_vs_avg_ratio', 'location_change', 'transactions_last_hour',
    'new_merchant', 'foreign_transaction', 'card_present',
    'declined_last_24h', 'device_match', 'minutes_since_last_txn',
    'merchant_risk_score', 'cvv_match', 'zip_match'
]

FEATURE_LABELS = {
    'hour_of_day': 'Hour of Day',
    'transaction_amount': 'Transaction Amount ($)',
    'avg_user_amount': 'User Avg Amount ($)',
    'amount_vs_avg_ratio': 'Amount vs User Average',
    'location_change': 'Location Changed',
    'transactions_last_hour': 'Transactions Last Hour',
    'new_merchant': 'New Merchant',
    'foreign_transaction': 'Foreign Transaction',
    'card_present': 'Card Present',
    'declined_last_24h': 'Declines Last 24h',
    'device_match': 'Known Device',
    'minutes_since_last_txn': 'Mins Since Last Txn',
    'merchant_risk_score': 'Merchant Risk Score',
    'cvv_match': 'CVV Match',
    'zip_match': 'ZIP Code Match'
}


def compute_business_cost(y_true, y_pred, avg_fraud_amount=285, false_positive_cost=12):
    """
    Real-world cost model:
    - False Negative (missed fraud): avg fraud loss
    - False Positive (blocking legit txn): customer service + churn cost
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    cost = (fn * avg_fraud_amount) + (fp * false_positive_cost)
    saved = tp * avg_fraud_amount
    return {
        'total_cost': int(cost),
        'fraud_saved': int(saved),
        'net_benefit': int(saved - cost),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_positives': int(tp),
        'true_negatives': int(tn)
    }


def find_optimal_threshold(model, X_val, y_val, avg_fraud_amount=285, fp_cost=12):
    """Find threshold that maximizes net business benefit."""
    probs = model.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.1, 0.9, 80)
    best = {'threshold': 0.5, 'net_benefit': -np.inf}
    for t in thresholds:
        preds = (probs >= t).astype(int)
        costs = compute_business_cost(y_val, preds, avg_fraud_amount, fp_cost)
        if costs['net_benefit'] > best['net_benefit']:
            best = {'threshold': round(float(t), 3), **costs}
    return best


def train():
    os.makedirs("models", exist_ok=True)
    df = pd.read_csv("data/transactions.csv")
    X = df[FEATURE_COLS]
    y = df['is_fraud']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=42)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)
    X_test_sc = scaler.transform(X_test)

    sm = SMOTE(random_state=42, sampling_strategy=0.3)
    X_res, y_res = sm.fit_resample(X_train_sc, y_train)

    print("Training XGBoost model...")
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=3,
        use_label_encoder=False,
        eval_metric='aucpr',
        random_state=42,
        verbosity=0
    )
    model.fit(X_res, y_res,
              eval_set=[(X_val_sc, y_val)],
              verbose=False)

    y_prob = model.predict_proba(X_test_sc)[:, 1]
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    print(f"ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")

    opt = find_optimal_threshold(model, X_val_sc, y_val)
    threshold = opt['threshold']
    print(f"Optimal threshold: {threshold} | Net benefit: ${opt['net_benefit']:,}")

    y_pred = (y_prob >= threshold).astype(int)
    print(classification_report(y_test, y_pred, target_names=['Legit', 'Fraud']))

    cost_metrics = compute_business_cost(y_test, y_pred)

    explainer = shap.TreeExplainer(model)
    shap_sample = X_test.iloc[:500]
    shap_values = explainer.shap_values(scaler.transform(shap_sample))

    metrics = {
        'roc_auc': round(roc_auc, 4),
        'pr_auc': round(pr_auc, 4),
        'optimal_threshold': threshold,
        'cost_metrics': cost_metrics,
        'feature_importance': dict(zip(
            FEATURE_COLS,
            [round(float(v), 4) for v in model.feature_importances_]
        )),
        'mean_shap_values': dict(zip(
            FEATURE_COLS,
            [round(float(v), 4) for v in np.abs(shap_values).mean(axis=0)]
        ))
    }

    pickle.dump(model, open("models/xgb_model.pkl", "wb"))
    pickle.dump(scaler, open("models/scaler.pkl", "wb"))
    pickle.dump(explainer, open("models/explainer.pkl", "wb"))
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open("models/feature_cols.json", "w") as f:
        json.dump({'features': FEATURE_COLS, 'labels': FEATURE_LABELS}, f, indent=2)

    print("\nModel artifacts saved to models/")
    return metrics


if __name__ == "__main__":
    train()
