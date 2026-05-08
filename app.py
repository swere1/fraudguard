import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import shap
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import random

st.set_page_config(
    page_title="FraudGuard | Analyst Workstation",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .stApp { background-color: #0f1117; }
    .metric-card {
        background: #1a1d27;
        border: 1px solid #2d3142;
        border-radius: 10px;
        padding: 16px 20px;
        margin: 4px 0;
    }
    .fraud-alert {
        background: linear-gradient(135deg, #2d0a0a, #1a0505);
        border: 1px solid #ff4444;
        border-radius: 12px;
        padding: 20px;
        margin: 12px 0;
    }
    .legit-alert {
        background: linear-gradient(135deg, #0a2d0a, #051a05);
        border: 1px solid #00cc44;
        border-radius: 12px;
        padding: 20px;
        margin: 12px 0;
    }
    .review-alert {
        background: linear-gradient(135deg, #2d2000, #1a1200);
        border: 1px solid #ffaa00;
        border-radius: 12px;
        padding: 20px;
        margin: 12px 0;
    }
    .txn-header { font-size: 13px; color: #8888aa; font-weight: 500; }
    .txn-value { font-size: 15px; color: #e0e0ff; font-weight: 600; }
    .reason-chip {
        display: inline-block;
        background: #1e2235;
        border: 1px solid #3d4166;
        border-radius: 20px;
        padding: 4px 12px;
        margin: 3px;
        font-size: 12px;
        color: #aab0d0;
    }
    .score-big {
        font-size: 56px;
        font-weight: 800;
        text-align: center;
        line-height: 1;
    }
    .section-header {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #5566aa;
        margin: 20px 0 8px 0;
        padding-bottom: 6px;
        border-bottom: 1px solid #1e2235;
    }
    div[data-testid="metric-container"] {
        background: #1a1d27;
        border: 1px solid #2d3142;
        border-radius: 8px;
        padding: 10px 16px;
    }
</style>
""", unsafe_allow_html=True)

import os
if not os.path.exists("models/xgb_model.pkl"):
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    exec(open("generate_data.py").read())
    exec(open("train_model.py").read())
@st.cache_resource
def load_artifacts():
    model    = pickle.load(open("models/xgb_model.pkl", "rb"))
    scaler   = pickle.load(open("models/scaler.pkl", "rb"))
    explainer= pickle.load(open("models/explainer.pkl", "rb"))
    metrics  = json.load(open("models/metrics.json"))
    feat     = json.load(open("models/feature_cols.json"))
    df       = pd.read_csv("data/transactions.csv")
    return model, scaler, explainer, metrics, feat, df

model, scaler, explainer, metrics, feat_info, df = load_artifacts()
FEATURES = feat_info['features']
LABELS   = feat_info['labels']
THRESHOLD = metrics['optimal_threshold']

def predict_transaction(txn_dict):
    X = pd.DataFrame([txn_dict])[FEATURES]
    X_sc = scaler.transform(X)
    prob = model.predict_proba(X_sc)[0][1]
    pred = int(prob >= THRESHOLD)
    sv = explainer.shap_values(X_sc)[0]
    shap_df = pd.DataFrame({
        'feature': [LABELS[f] for f in FEATURES],
        'shap_value': sv,
        'raw_value': [txn_dict[f] for f in FEATURES]
    }).sort_values('shap_value', key=abs, ascending=False)
    return prob, pred, shap_df

def get_risk_level(prob):
    if prob >= 0.7:   return "HIGH RISK", "#ff4444", "🚨"
    elif prob >= 0.35: return "REVIEW",    "#ffaa00", "⚠️"
    else:              return "APPROVED",  "#00cc44", "✅"

def format_reason(row):
    direction = "↑ increases" if row['shap_value'] > 0 else "↓ decreases"
    return f"{row['feature']} {direction} risk"

with st.sidebar:
    st.markdown("### 🛡️ FraudGuard")
    st.markdown("<p style='color:#5566aa; font-size:12px;'>Analyst Workstation v1.0</p>", unsafe_allow_html=True)
    st.divider()

    page = st.radio("Navigation", [
        "🔍 Transaction Analyzer",
        "📊 Model Performance",
        "💰 Business Impact",
        "📁 Batch Review"
    ], label_visibility="collapsed")
    st.divider()
    st.markdown("<p class='section-header'>Model Status</p>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:#00cc44; font-size:13px;'>● Live — XGBoost v1.0</p>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:#aab0d0; font-size:12px;'>ROC-AUC: <b>{metrics['roc_auc']}</b></p>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:#aab0d0; font-size:12px;'>PR-AUC: <b>{metrics['pr_auc']}</b></p>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:#aab0d0; font-size:12px;'>Threshold: <b>{THRESHOLD}</b></p>", unsafe_allow_html=True)


if "Transaction Analyzer" in page:
    st.markdown("## Transaction Analyzer")
    st.markdown("<p style='color:#8888aa;'>Enter transaction details below or load a sample to get an instant fraud risk score with AI explanations.</p>", unsafe_allow_html=True)

    col_load1, col_load2, col_load3 = st.columns([1,1,4])
    with col_load1:
        if st.button("🚨 Load Fraud Sample"):
            fraud_sample = df[df['is_fraud']==1].sample(1).iloc[0]
            st.session_state['sample'] = fraud_sample
    with col_load2:
        if st.button("✅ Load Legit Sample"):
            legit_sample = df[df['is_fraud']==0].sample(1).iloc[0]
            st.session_state['sample'] = legit_sample

    sample = st.session_state.get('sample', df.iloc[0])

    st.markdown("<p class='section-header'>Transaction Details</p>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**💳 Transaction**")
        amount = st.number_input("Amount ($)", 0.01, 50000.0,
                                  float(sample.get('transaction_amount', 120.0)), step=0.01)
        avg_amt = st.number_input("User's Avg Amount ($)", 1.0, 5000.0,
                                   float(sample.get('avg_user_amount', 95.0)), step=0.01)
        hour = st.slider("Hour of Day (0-23)", 0, 23, int(sample.get('hour_of_day', 14)))
        merchant_risk = st.selectbox("Merchant Risk Score",
                                      [0, 1, 2],
                                      index=int(sample.get('merchant_risk_score', 0)),
                                      format_func=lambda x: {0:'Low',1:'Medium',2:'High'}[x])
    with c2:
        st.markdown("**📍 Location & Device**")
        location_change = st.selectbox("Location Changed?", [0,1],
                                        index=int(sample.get('location_change', 0)),
                                        format_func=lambda x: "Yes" if x else "No")
        foreign_txn = st.selectbox("Foreign Transaction?", [0,1],
                                    index=int(sample.get('foreign_transaction', 0)),
                                    format_func=lambda x: "Yes" if x else "No")
        device_match = st.selectbox("Known Device?", [1,0],
                                     index=0 if int(sample.get('device_match',1))==1 else 1,
                                     format_func=lambda x: "Yes" if x else "No")
        card_present = st.selectbox("Card Present?", [1,0],
                                     index=0 if int(sample.get('card_present',1))==1 else 1,
                                     format_func=lambda x: "Yes" if x else "No")
    with c3:
        st.markdown("**🔐 Security Signals**")
        cvv_match = st.selectbox("CVV Match?", [1,0],
                                  index=0 if int(sample.get('cvv_match',1))==1 else 1,
                                  format_func=lambda x: "Yes" if x else "No")
        zip_match = st.selectbox("ZIP Code Match?", [1,0],
                                  index=0 if int(sample.get('zip_match',1))==1 else 1,
                                  format_func=lambda x: "Yes" if x else "No")
        velocity = st.slider("Transactions Last Hour", 0, 20, int(sample.get('transactions_last_hour', 1)))
        declined = st.slider("Declines Last 24h", 0, 10, int(sample.get('declined_last_24h', 0)))
        new_merchant = st.selectbox("New Merchant?", [0,1],
                                     index=int(sample.get('new_merchant', 0)),
                                     format_func=lambda x: "Yes" if x else "No")
        mins_since = st.number_input("Minutes Since Last Txn", 0.0, 10000.0,
                                      float(sample.get('minutes_since_last_txn', 45.0)), step=1.0)

    txn = {
        'hour_of_day': hour,
        'transaction_amount': amount,
        'avg_user_amount': avg_amt,
        'amount_vs_avg_ratio': round(amount / (avg_amt + 1e-9), 3),
        'location_change': location_change,
        'transactions_last_hour': velocity,
        'new_merchant': new_merchant,
        'foreign_transaction': foreign_txn,
        'card_present': card_present,
        'declined_last_24h': declined,
        'device_match': device_match,
        'minutes_since_last_txn': mins_since,
        'merchant_risk_score': merchant_risk,
        'cvv_match': cvv_match,
        'zip_match': zip_match
    }

    st.markdown("---")
    analyze_btn = st.button("🔍 Analyze Transaction", type="primary", use_container_width=True)

    if analyze_btn or 'last_result' in st.session_state:
        if analyze_btn:
            prob, pred, shap_df = predict_transaction(txn)
            st.session_state['last_result'] = (prob, pred, shap_df)
        else:
            prob, pred, shap_df = st.session_state['last_result']
            prob, pred, shap_df = predict_transaction(txn)

        risk_label, risk_color, risk_icon = get_risk_level(prob)
        alert_class = "fraud-alert" if prob>=0.7 else ("review-alert" if prob>=0.35 else "legit-alert")

        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            st.markdown(f"""
            <div class="{alert_class}">
                <div style='text-align:center'>
                    <div style='font-size:40px'>{risk_icon}</div>
                    <div class='score-big' style='color:{risk_color}'>{prob*100:.0f}</div>
                    <div style='color:#aab0d0; font-size:13px; margin-top:4px'>FRAUD RISK SCORE</div>
                    <div style='color:{risk_color}; font-size:18px; font-weight:700; margin-top:8px'>{risk_label}</div>
                    <div style='color:#5566aa; font-size:11px; margin-top:6px'>Threshold: {THRESHOLD}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            gauge = go.Figure(go.Indicator(
                mode="gauge",
                value=prob*100,
                gauge={
                    'axis': {'range': [0, 100], 'tickcolor': '#5566aa'},
                    'bar': {'color': risk_color, 'thickness': 0.25},
                    'bgcolor': '#1a1d27',
                    'bordercolor': '#2d3142',
                    'steps': [
                        {'range': [0, 35],  'color': '#0a1a0a'},
                        {'range': [35, 70], 'color': '#1a1200'},
                        {'range': [70, 100],'color': '#1a0505'},
                    ],
                    'threshold': {
                        'line': {'color': '#ffffff', 'width': 2},
                        'thickness': 0.8,
                        'value': THRESHOLD*100
                    }
                }
            ))
            gauge.update_layout(
                height=180, margin=dict(l=20,r=20,t=10,b=10),
                paper_bgcolor='rgba(0,0,0,0)', font_color='#aab0d0'
            )
            st.plotly_chart(gauge, use_container_width=True)

        with res_col2:
            st.markdown("<p class='section-header'>Why this score? — SHAP Explanation</p>", unsafe_allow_html=True)
            top = shap_df.head(8)
            colors = ['#ff4444' if v > 0 else '#00cc44' for v in top['shap_value']]
            fig = go.Figure(go.Bar(
                x=top['shap_value'],
                y=top['feature'],
                orientation='h',
                marker_color=colors,
                text=[f"{v:+.3f}" for v in top['shap_value']],
                textposition='outside',
                textfont=dict(color='#aab0d0', size=11)
            ))
            fig.update_layout(
                height=280, margin=dict(l=10, r=60, t=10, b=10),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#aab0d0',
                xaxis=dict(
                    title="Impact on Fraud Score",
                    gridcolor='#1e2235',
                    zerolinecolor='#3d4166',
                    title_font_color='#5566aa'
                ),
                yaxis=dict(gridcolor='#1e2235')
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("<p class='section-header'>Top Risk Reasons</p>", unsafe_allow_html=True)
            reasons_html = ""
            for _, row in top.head(5).iterrows():
                reasons_html += f"<span class='reason-chip'>{format_reason(row)}</span>"
            st.markdown(reasons_html, unsafe_allow_html=True)

            st.markdown("<p class='section-header'>Analyst Decision</p>", unsafe_allow_html=True)
            dec_col1, dec_col2, dec_col3 = st.columns(3)
            with dec_col1:
                if st.button("✅ Approve", use_container_width=True):
                    st.success("Transaction approved and logged.")
            with dec_col2:
                if st.button("🔍 Flag for Review", use_container_width=True):
                    st.warning("Flagged for manual review.")
            with dec_col3:
                if st.button("🚫 Decline", use_container_width=True):
                    st.error("Transaction declined.")


elif "Model Performance" in page:
    st.markdown("## Model Performance")
    st.markdown("<p style='color:#8888aa;'>Full evaluation metrics on held-out test set (10,000 transactions).</p>", unsafe_allow_html=True)

    cm = metrics['cost_metrics']
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("ROC-AUC",  f"{metrics['roc_auc']:.4f}", "Excellent")
    col2.metric("PR-AUC",   f"{metrics['pr_auc']:.4f}",  "Imbalanced baseline: 0.017")
    col3.metric("Precision", f"{cm['true_positives']/(cm['true_positives']+cm['false_positives'])*100:.1f}%")
    col4.metric("Recall",    f"{cm['true_positives']/(cm['true_positives']+cm['false_negatives'])*100:.1f}%")

    st.markdown("<p class='section-header'>Feature Importance (SHAP Mean Absolute Values)</p>", unsafe_allow_html=True)
    shap_vals = metrics['mean_shap_values']
    shap_sorted = sorted(shap_vals.items(), key=lambda x: x[1], reverse=True)
    names  = [LABELS.get(k, k) for k,_ in shap_sorted]
    values = [v for _,v in shap_sorted]
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation='h',
        marker=dict(
            color=values,
            colorscale=[[0,'#1a1d27'],[0.5,'#4466ff'],[1.0,'#ff4444']],
            showscale=False
        )
    ))
    fig.update_layout(
        height=420, margin=dict(l=10, r=30, t=10, b=10),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color='#aab0d0',
        xaxis=dict(title="Mean |SHAP|", gridcolor='#1e2235', zerolinecolor='#3d4166'),
        yaxis=dict(autorange='reversed', gridcolor='#1e2235')
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("<p class='section-header'>Confusion Matrix</p>", unsafe_allow_html=True)
    z = [[cm['true_negatives'], cm['false_positives']],
         [cm['false_negatives'], cm['true_positives']]]
    fig2 = go.Figure(go.Heatmap(
        z=z,
        x=['Predicted Legit','Predicted Fraud'],
        y=['Actual Legit','Actual Fraud'],
        colorscale=[[0,'#1a1d27'],[0.5,'#2d3d7a'],[1,'#4466ff']],
        text=[[str(v) for v in row] for row in z],
        texttemplate="%{text}",
        textfont={"size": 22, "color": "white"},
        showscale=False
    ))
    fig2.update_layout(
        height=300, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color='#aab0d0'
    )
    st.plotly_chart(fig2, use_container_width=True)


elif "Business Impact" in page:
    st.markdown("## Business Cost & Impact Analysis")
    st.markdown("<p style='color:#8888aa;'>Adjust cost assumptions to see real business impact. This is how real fraud teams think.</p>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        fraud_cost = st.slider("Avg Fraud Loss per Case ($)", 50, 2000, 285)
        fp_cost    = st.slider("False Positive Cost ($ per blocked legit txn)", 1, 100, 12)
    with c2:
        st.markdown("<p class='section-header'>What these costs mean</p>", unsafe_allow_html=True)
        st.markdown("""
        <p style='color:#8888aa; font-size:13px;'>
        <b style='color:#ff4444'>False Negative</b> = Missed fraud = full transaction loss + liability<br><br>
        <b style='color:#ffaa00'>False Positive</b> = Blocked legit transaction = customer service cost, 
        potential churn, brand damage. Typically $10–$25 per incident.
        </p>
        """, unsafe_allow_html=True)

    cm = metrics['cost_metrics']
    fn_cost = cm['false_negatives'] * fraud_cost
    fp_total = cm['false_positives'] * fp_cost
    total_cost = fn_cost + fp_total
    fraud_saved = cm['true_positives'] * fraud_cost
    net = fraud_saved - total_cost

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Fraud Caught",     f"${fraud_saved:,}",  f"{cm['true_positives']} cases")
    col2.metric("Missed Fraud Cost",f"${fn_cost:,}",       f"{cm['false_negatives']} cases", delta_color="inverse")
    col3.metric("False Positive Cost", f"${fp_total:,}",   f"{cm['false_positives']} blocked", delta_color="inverse")
    col4.metric("Net Benefit",      f"${net:,}", "vs no model")

    thresholds = np.linspace(0.05, 0.95, 50)
    rows = []
    X_sample = df.sample(5000, random_state=1)[FEATURES]
    y_sample = df.sample(5000, random_state=1)['is_fraud']
    X_sc = scaler.transform(X_sample)
    probs = model.predict_proba(X_sc)[:,1]
    for t in thresholds:
        preds = (probs >= t).astype(int)
        from sklearn.metrics import confusion_matrix as cm_fn
        tn, fp, fn, tp = cm_fn(y_sample, preds).ravel()
        net_b = (tp * fraud_cost) - (fn * fraud_cost) - (fp * fp_cost)
        rows.append({'threshold': t, 'net_benefit': net_b, 'fp': fp, 'fn': fn, 'tp': tp})
    cost_df = pd.DataFrame(rows)

    st.markdown("<p class='section-header'>Net Benefit vs Threshold (sensitivity analysis)</p>", unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cost_df['threshold'], y=cost_df['net_benefit'],
        mode='lines', name='Net Benefit',
        line=dict(color='#4466ff', width=2),
        fill='tozeroy', fillcolor='rgba(68,102,255,0.1)'
    ))
    best_t = cost_df.loc[cost_df['net_benefit'].idxmax(), 'threshold']
    fig.add_vline(x=best_t, line_dash="dash", line_color="#00cc44",
                  annotation_text=f"Optimal: {best_t:.2f}", annotation_font_color="#00cc44")
    fig.add_vline(x=THRESHOLD, line_dash="dot", line_color="#ffaa00",
                  annotation_text=f"Current: {THRESHOLD}", annotation_font_color="#ffaa00")
    fig.update_layout(
        height=320, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color='#aab0d0',
        xaxis=dict(title="Decision Threshold", gridcolor='#1e2235'),
        yaxis=dict(title="Net Benefit ($)", gridcolor='#1e2235')
    )
    st.plotly_chart(fig, use_container_width=True)


elif "Batch Review" in page:
    st.markdown("## Batch Transaction Review")
    st.markdown("<p style='color:#8888aa;'>Review a sample of recent transactions with model scores applied.</p>", unsafe_allow_html=True)

    n = st.slider("Number of transactions to score", 20, 200, 50)
    sample_df = df.sample(n, random_state=42).copy()
    X_sc = scaler.transform(sample_df[FEATURES])
    sample_df['fraud_score'] = model.predict_proba(X_sc)[:,1]
    sample_df['risk'] = sample_df['fraud_score'].apply(
        lambda p: "🚨 High Risk" if p>=0.7 else ("⚠️ Review" if p>=0.35 else "✅ Approved"))
    sample_df['fraud_score_pct'] = (sample_df['fraud_score']*100).round(1)

    col1, col2, col3 = st.columns(3)
    col1.metric("High Risk",  int((sample_df['fraud_score']>=0.7).sum()))
    col2.metric("Review",     int(((sample_df['fraud_score']>=0.35)&(sample_df['fraud_score']<0.7)).sum()))
    col3.metric("Approved",   int((sample_df['fraud_score']<0.35).sum()))

    display_cols = ['transaction_id','transaction_amount','foreign_transaction',
                    'location_change','transactions_last_hour','fraud_score_pct','risk']
    st.dataframe(
        sample_df[display_cols].rename(columns={
            'transaction_id':'ID',
            'transaction_amount':'Amount ($)',
            'foreign_transaction':'Foreign',
            'location_change':'Loc Change',
            'transactions_last_hour':'Velocity',
            'fraud_score_pct':'Fraud Score (%)',
            'risk':'Decision'
        }).sort_values('Fraud Score (%)', ascending=False),
        height=460,
        use_container_width=True
    )

    csv = sample_df.to_csv(index=False).encode()
    st.download_button("⬇️ Export Scored Transactions", csv, "scored_transactions.csv", "text/csv")
