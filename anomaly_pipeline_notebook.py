"""
Anomaly Detection Mini-Project (runnable script)
Generates synthetic dataset, trains IsolationForest & LOF, optionally trains Autoencoder (if TensorFlow available),
saves artifacts to ./artifacts
"""
import os
os.makedirs("artifacts", exist_ok=True)
import numpy as np, pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import classification_report, confusion_matrix
import joblib, matplotlib.pyplot as plt

# Data
X, y = make_classification(n_samples=30000, n_features=20, n_informative=6, n_redundant=2,
                           n_clusters_per_class=2, weights=[0.995, 0.005], flip_y=0, random_state=42)
df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, X.shape[1]+1)]); df['Class'] = y

# Split & scale
train_df, test_df = train_test_split(df, test_size=0.3, stratify=df['Class'], random_state=42)
X_train = train_df.drop('Class', axis=1).values; y_train = train_df['Class'].values
X_test = test_df.drop('Class', axis=1).values; y_test = test_df['Class'].values
scaler = StandardScaler(); scaler.fit(X_train); X_train_s = scaler.transform(X_train); X_test_s = scaler.transform(X_test)

# IsolationForest
iso = IsolationForest(n_estimators=200, contamination=0.005, random_state=42); iso.fit(X_train_s)
iso_pred_bin = (iso.predict(X_test_s) == -1).astype(int)

# LOF (novelty=True)
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.005, novelty=True); lof.fit(X_train_s)
lof_pred_bin = (lof.predict(X_test_s) == -1).astype(int)

# Eval
print("ISO report:\\n", classification_report(y_test, iso_pred_bin, zero_division=0))
print("LOF report:\\n", classification_report(y_test, lof_pred_bin, zero_division=0))

# Save
joblib.dump(scaler, "artifacts/scaler.joblib"); joblib.dump(iso, "artifacts/isolation_forest.joblib"); joblib.dump(lof, "artifacts/lof_novel.joblib")

# Visualize (first two scaled features)
plt.figure(figsize=(6,4)); plt.scatter(X_test_s[:,0], X_test_s[:,1], s=6, alpha=0.4)
anoms = X_test_s[iso_pred_bin==1]; 
if len(anoms)>0: plt.scatter(anoms[:,0], anoms[:,1], s=8, alpha=0.8, color='red')
plt.title("ISO anomalies (first two features)"); plt.savefig("artifacts/iso_anomalies_scatter.png")
print("Artifacts written to ./artifacts/")
