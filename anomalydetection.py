import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

# Create synthetic transaction data
np.random.seed(42)
normal_data = np.random.normal(loc=50, scale=5, size=100)
anomalies = np.random.normal(loc=80, scale=2, size=5)
data = np.concatenate([normal_data, anomalies])
df = pd.DataFrame({'Transaction_Amount': data})

# Train Isolation Forest
iso = IsolationForest(contamination=0.05, random_state=42)
df['Anomaly'] = iso.fit_predict(df[['Transaction_Amount']])

# Visualize
plt.figure(figsize=(8,4))
plt.scatter(range(len(df)), df['Transaction_Amount'],
            c=df['Anomaly'].map({1:'blue', -1:'red'}))
plt.title("Anomaly Detection using Isolation Forest")
plt.xlabel("Transaction Index")
plt.ylabel("Amount")
plt.show()

print(df[df['Anomaly'] == -1])
