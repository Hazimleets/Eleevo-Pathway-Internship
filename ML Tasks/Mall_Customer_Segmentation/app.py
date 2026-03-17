import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

# =============================
# LOAD TRAINED ARTIFACTS
# =============================
kmeans = joblib.load("models/kmeans.pkl")
scaler = joblib.load("models/scaler.pkl")

st.set_page_config(page_title="Mall Customer Segmentation", layout="wide")
st.title("🛍️ Advanced Mall Customer Segmentation System")

uploaded_file = st.file_uploader("Upload Customer Dataset", type=["csv"])

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    # =============================
    # RAW DATA
    # =============================
    st.header("📄 Raw Dataset")
    st.dataframe(df)

    # =============================
    # EDA SECTION
    # =============================
    st.header("📊 Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Dataset Info")
        st.text(df.info())

    with col2:
        st.subheader("Statistical Summary")
        st.dataframe(df.describe())

    st.subheader("Pair Plot (Income vs Spending)")
    fig_pair = sns.pairplot(
        df[['Annual Income (k$)', 'Spending Score (1-100)']]
    )
    st.pyplot(fig_pair)

    # =============================
    # PREPROCESSING
    # =============================
    st.header("⚙️ Data Preprocessing")

    features = ['Annual Income (k$)', 'Spending Score (1-100)']
    X = df[features]
    X_scaled = scaler.transform(X)

    st.success("Data standardized using StandardScaler")

    # =============================
    # KMEANS CLUSTERING
    # =============================
    st.header("🔵 KMeans Clustering")

    df["KMeans_Cluster"] = kmeans.predict(X_scaled)

    fig1, ax1 = plt.subplots()
    sns.scatterplot(
        data=df,
        x='Annual Income (k$)',
        y='Spending Score (1-100)',
        hue='KMeans_Cluster',
        palette='Set2',
        ax=ax1
    )
    st.pyplot(fig1)

    st.subheader("Average Spending per KMeans Cluster")
    st.bar_chart(
        df.groupby("KMeans_Cluster")['Spending Score (1-100)'].mean()
    )

    # =============================
    # DBSCAN (ADVANCED FEATURE)
    # =============================
    st.header("🧪 DBSCAN Clustering (Advanced)")

    eps = st.slider("eps", 0.1, 2.0, 0.5, step=0.1)
    min_samples = st.slider("min_samples", 1, 10, 5)

    from sklearn.cluster import DBSCAN
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    df["DBSCAN_Cluster"] = dbscan.fit_predict(X_scaled)

    fig2, ax2 = plt.subplots()
    sns.scatterplot(
        data=df,
        x='Annual Income (k$)',
        y='Spending Score (1-100)',
        hue='DBSCAN_Cluster',
        palette='Set1',
        ax=ax2
    )
    st.pyplot(fig2)

else:
    st.info("Please upload the dataset to view analysis and clustering.")
