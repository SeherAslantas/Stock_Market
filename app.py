
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import os

st.set_page_config(
    page_title="Stock Market Anomaly Detection",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Market Analysis & Anomaly Detection")
st.write("Hisse senedi fiyatları ve işlem hacimleri üzerinden DBSCAN ile anomali analizi.")

# Dosyaları yükle
@st.cache_data
def load_data():
    return pd.read_csv("stock_anomaly_results.csv")

try:
    data = load_data()
    dbscan = joblib.load("dbscan_model.pkl")
    scaler = joblib.load("dbscan_scaler.pkl")

except FileNotFoundError as e:
    st.error(f"Dosya bulunamadı: {e}")
    st.stop()

if "Cluster" not in data.columns:
    st.error("CSV dosyasında Cluster sütunu bulunamadı.")
    st.stop()

if not {"Close", "Volume"}.issubset(data.columns):
    st.error("CSV dosyasında Close ve Volume sütunları bulunamadı.")
    st.stop()

# Tarih sütununu bul
date_col = next(
    (c for c in data.columns if c.lower() in ["date", "datetime", "time"]),
    None
)

if date_col is None and len(data.columns) > 0:
    first_col = data.columns[0]
    if first_col.lower().startswith("unnamed"):
        date_col = first_col

if date_col:
    data[date_col] = pd.to_datetime(data[date_col], errors="coerce")

# Anomalileri ayır
anomalies = data[data["Cluster"] == -1]

# Sidebar
st.sidebar.header("Analysis Settings")

show_data = st.sidebar.checkbox("Show Full Dataset", False)

# Metrikler
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", f"{len(data):,}")
col2.metric("Anomalies", f"{len(anomalies):,}")
col3.metric(
    "Normal Records",
    f"{len(data) - len(anomalies):,}"
)
col4.metric(
    "Anomaly Rate",
    f"%{len(anomalies) / len(data) * 100:.2f}" if len(data) else "%0"
)

st.divider()

# Kapanış fiyatı
st.subheader("Closing Price Analysis")

if date_col:
    fig = px.line(
        data,
        x=date_col,
        y="Close",
        title="Stock Closing Prices Over Time"
    )
else:
    fig = px.line(data, y="Close", title="Stock Closing Prices")

st.plotly_chart(fig, use_container_width=True)

# İşlem hacmi
st.subheader("Trading Volume")

if date_col:
    fig = px.bar(
        data,
        x=date_col,
        y="Volume",
        title="Trading Volume Over Time"
    )
else:
    fig = px.bar(data, y="Volume", title="Trading Volume")

st.plotly_chart(fig, use_container_width=True)

st.divider()

# Anomali grafiği
st.subheader("DBSCAN Anomaly Detection")

fig = px.scatter(
    data,
    x="Close",
    y="Volume",
    color="Cluster",
    color_discrete_map={
        -1: "red",
        0: "blue"
    },
    title="Normal vs Anomalous Stock Movements",
    hover_data=[date_col] if date_col else None
)

st.plotly_chart(fig, use_container_width=True)

# Anomali kayıtları
st.subheader("Detected Anomalies")

st.write(f"Detected anomaly count: **{len(anomalies)}**")

st.dataframe(anomalies, use_container_width=True)

# CSV indirme
st.download_button(
    label="Download Anomaly Results",
    data=anomalies.to_csv(index=False).encode("utf-8"),
    file_name="stock_anomalies.csv",
    mime="text/csv"
)

if show_data:
    st.subheader("Complete Dataset")
    st.dataframe(data, use_container_width=True)

st.success("Stock market analysis completed successfully!")
