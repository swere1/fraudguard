import numpy as np
import pandas as pd
import os

np.random.seed(42)

def generate_fraud_dataset(n_samples=50000):
    n_fraud = int(n_samples * 0.017)
    n_legit = n_samples - n_fraud

    def make_transactions(n, is_fraud):
        if not is_fraud:
            p = np.array([0.01]*6 + [0.03]*4 + [0.08]*4 + [0.06]*4 + [0.04]*6, dtype=float)
        else:
            p = np.array([0.07]*6 + [0.02]*4 + [0.03]*4 + [0.03]*4 + [0.04]*6, dtype=float)
        p /= p.sum()
        hour = np.random.choice(np.arange(24), n, p=p)

        avg_amount = np.random.uniform(20, 500, n)
        if is_fraud:
            amount = np.where(np.random.rand(n) < 0.6,
                              avg_amount * np.random.uniform(2, 8, n),
                              np.random.uniform(1, 15, n))
        else:
            amount = avg_amount * np.random.uniform(0.5, 1.5, n)

        lc_p   = [0.05, 0.95] if not is_fraud else [0.7, 0.3]
        nm_p   = [0.15, 0.85] if not is_fraud else [0.7, 0.3]
        ft_p   = [0.08, 0.92] if not is_fraud else [0.55, 0.45]
        cp_p   = [0.8,  0.2]  if not is_fraud else [0.25, 0.75]
        dm_p   = [0.95, 0.05] if not is_fraud else [0.4, 0.6]
        cvv_p  = [0.98, 0.02] if not is_fraud else [0.55, 0.45]
        zip_p  = [0.95, 0.05] if not is_fraud else [0.5, 0.5]

        return pd.DataFrame({
            'hour_of_day':            hour,
            'transaction_amount':     np.round(amount, 2),
            'avg_user_amount':        np.round(avg_amount, 2),
            'amount_vs_avg_ratio':    np.round(amount / (avg_amount + 1e-9), 3),
            'location_change':        np.random.choice([1, 0], n, p=lc_p),
            'transactions_last_hour': np.clip(np.random.poisson(1.5 if not is_fraud else 6, n), 0, 20),
            'new_merchant':           np.random.choice([1, 0], n, p=nm_p),
            'foreign_transaction':    np.random.choice([1, 0], n, p=ft_p),
            'card_present':           np.random.choice([1, 0], n, p=cp_p),
            'declined_last_24h':      np.clip(np.random.poisson(0.1 if not is_fraud else 1.8, n), 0, 10),
            'device_match':           np.random.choice([1, 0], n, p=dm_p),
            'minutes_since_last_txn': np.round(np.random.exponential(120 if not is_fraud else 8, n), 1),
            'merchant_risk_score':    np.random.choice([0, 1, 2], n, p=[0.7,0.2,0.1] if not is_fraud else [0.15,0.25,0.6]),
            'cvv_match':              np.random.choice([1, 0], n, p=cvv_p),
            'zip_match':              np.random.choice([1, 0], n, p=zip_p),
            'is_fraud':               int(is_fraud)
        })

    legit = make_transactions(n_legit, is_fraud=False)
    fraud = make_transactions(n_fraud, is_fraud=True)
    df = pd.concat([legit, fraud]).sample(frac=1, random_state=42).reset_index(drop=True)
    df.insert(0, 'transaction_id', [f"TXN-{100000+i}" for i in range(len(df))])
    return df

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_fraud_dataset()
    df.to_csv("data/transactions.csv", index=False)
    print(f"Dataset: {len(df)} rows, {df['is_fraud'].sum()} fraud ({df['is_fraud'].mean()*100:.2f}%)")
