

import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score

# =============================
# DATA LOADING
# =============================
def load_data(path):
    return pd.read_csv(path)

# =============================
# PREPROCESSING
# =============================
def preprocess_data(df):
    features = ['Annual Income (k$)', 'Spending Score (1-100)']
    X = df[features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X, X_scaled, scaler

# =============================
# KMEANS TRAINING
# =============================
def train_kmeans(X_scaled, k=5):
    model = KMeans(n_clusters=k, random_state=42)
    labels = model.fit_predict(X_scaled)
    return model, labels

# =============================
# DBSCAN
# =============================
def run_dbscan(X_scaled, eps=0.5, min_samples=5):
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X_scaled)
    return labels

# =============================
# PIPELINE EXECUTION
# =============================
if __name__ == "__main__":

    # CSV is in the SAME folder
    df = load_data("Mall_Customers.csv")

    X, X_scaled, scaler = preprocess_data(df)

    kmeans_model, kmeans_labels = train_kmeans(X_scaled, k=5)
    df["KMeans_Cluster"] = kmeans_labels

    dbscan_labels = run_dbscan(X_scaled)
    df["DBSCAN_Cluster"] = dbscan_labels

    sil_score = silhouette_score(X_scaled, kmeans_labels)

    # SAVE INSIDE models/ (NO ../)
    joblib.dump(kmeans_model, "models/kmeans.pkl")
    joblib.dump(scaler, "models/scaler.pkl")

    print("✅ Training completed successfully")
    print(f"Silhouette Score: {sil_score:.3f}")
