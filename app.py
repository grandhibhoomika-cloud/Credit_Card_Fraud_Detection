import streamlit as st
import pandas as pd

df = pd.read_csv("creditcard.csv")

st.title("💳 Credit Card Fraud Detection Dashboard")

st.write("Dataset Overview")

st.write("Shape:", df.shape)

st.subheader("First 5 Rows")
st.dataframe(df.head())

st.subheader("Fraud vs Genuine Transactions")

fraud_count = df["Class"].value_counts()

st.write(fraud_count)
st.subheader("Transaction Distribution")
st.bar_chart(fraud_count)

# Fraud Percentage

total_transactions = len(df)

fraud_transactions = df["Class"].sum()

fraud_percentage = (fraud_transactions / total_transactions) * 100

st.subheader("Fraud Statistics")

st.metric(
    label="Fraud Percentage",
    value=f"{fraud_percentage:.4f}%"
)

# Pie Chart

chart_data = pd.DataFrame({
    "Category": ["Genuine", "Fraud"],
    "Count": [
        fraud_count[0],
        fraud_count[1]
    ]
})

st.subheader("Fraud vs Genuine Percentage")

st.dataframe(chart_data)

st.subheader("Model Performance (Random Forest)")

st.write("Accuracy: 99.90%")
st.write("Precision: 97%")
st.write("Recall: 77%")
st.write("F1 Score: 86%")

st.subheader("Top Important Features")

importance_df = pd.DataFrame({
    "Feature": ["V17", "V12", "V14", "V10", "V16"],
    "Importance": [0.1575, 0.1348, 0.1246, 0.0811, 0.0746]
})

st.bar_chart(
    importance_df.set_index("Feature")
)