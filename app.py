
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Page Configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Load Dataset and Model
df = pd.read_csv("creditcard.csv")
model = joblib.load("models/fraud_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Title
st.title("💳 Credit Card Fraud Detection and Analysis")
st.markdown("### Machine Learning Based Fraud Detection Dashboard")
st.write("Analyze transactions and identify potentially fraudulent activities.")

st.divider()

# Dataset Statistics
total_transactions = len(df)
total_fraud = int(df["Class"].sum())
total_normal = total_transactions - total_fraud
fraud_percentage = (total_fraud / total_transactions) * 100

# Dashboard Metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Transactions", f"{total_transactions:,}")
col2.metric("Normal Transactions", f"{total_normal:,}")
col3.metric("Fraud Transactions", f"{total_fraud:,}")
col4.metric("Fraud Percentage", f"{fraud_percentage:.2f}%")

st.divider()

# Graph Section
st.header("📊 Data Analysis")

col1, col2 = st.columns(2)

# Pie Chart
with col1:
    st.subheader("Normal vs Fraud Transactions")

    fig1, ax1 = plt.subplots(figsize=(5, 5))

    ax1.pie(
        [total_normal, total_fraud],
        labels=["Normal", "Fraud"],
        autopct="%1.2f%%",
        startangle=90,
        colors=["#2ECC71", "#E74C3C"]
    )

    ax1.set_title("Transaction Distribution")
    st.pyplot(fig1)

# Amount Distribution
with col2:
    st.subheader("Transaction Amount Analysis")

    fig2, ax2 = plt.subplots(figsize=(6, 5))

    sns.histplot(
        df["Amount"],
        bins=50,
        color="royalblue",
        ax=ax2
    )

    ax2.set_xlabel("Transaction Amount")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Amount Distribution")

    st.pyplot(fig2)

st.divider()

# Model Evaluation
st.header("🤖 Machine Learning Model Performance")

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
col2.metric("Precision", f"{precision * 100:.2f}%")
col3.metric("Recall", f"{recall * 100:.2f}%")
col4.metric("F1 Score", f"{f1 * 100:.2f}%")

# Confusion Matrix
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig3, ax3 = plt.subplots(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Fraud"],
    yticklabels=["Normal", "Fraud"],
    ax=ax3
)

ax3.set_xlabel("Predicted Class")
ax3.set_ylabel("Actual Class")

st.pyplot(fig3)

st.divider()

# Fraud Transactions Table
st.header("🚨 Fraud Transactions")

fraud_df = df[df["Class"] == 1]

st.write("Actual fraudulent transactions present in the dataset.")

st.dataframe(fraud_df.head(100), use_container_width=True)

# Download Fraud Data
csv_data = fraud_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Fraud Transactions CSV",
    data=csv_data,
    file_name="fraud_transactions.csv",
    mime="text/csv"
)

st.divider()

# Transaction Testing
st.header("🔍 Test a Transaction")

st.write("Select a transaction from the dataset to check the model prediction.")

transaction_index = st.number_input(
    "Transaction Row Number",
    min_value=0,
    max_value=len(df) - 1,
    value=0,
    step=1
)

if st.button("Detect Fraud", type="primary"):

    transaction = df.iloc[[int(transaction_index)]].drop(
        "Class",
        axis=1
    )

    transaction[["Time", "Amount"]] = scaler.transform(
        transaction[["Time", "Amount"]]
    )

    prediction = model.predict(transaction)[0]
    actual_class = int(df.iloc[int(transaction_index)]["Class"])

    if prediction == 1:
        st.error("⚠️ Model Prediction: Potential Fraud Transaction")
    else:
        st.success("✅ Model Prediction: Normal Transaction")

    if actual_class == 1:
        st.write("Actual Dataset Class: Fraud")
    else:
        st.write("Actual Dataset Class: Normal")

    if prediction == actual_class:
        st.info("Prediction matches the actual dataset label.")
    else:
        st.warning("Prediction does not match the actual dataset label.")

# Footer
st.caption(
    "Educational Machine Learning Project | Historical Kaggle Dataset"
)
