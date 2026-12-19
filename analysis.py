
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("creditcard.csv")

# Display dataset information
print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Check duplicate rows
print("\nDuplicate Rows:", df.duplicated().sum())

# Count normal and fraudulent transactions
print("\nTransaction Class Counts:")
print(df["Class"].value_counts())

# Plot transaction class distribution
plt.figure(figsize=(6, 4))
sns.countplot(x="Class", data=df)
plt.title("Normal vs Fraudulent Transactions")
plt.xlabel("Transaction Class (0 = Normal, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.savefig("outputs/class_distribution.png")
plt.show()

# Plot transaction amount distribution
plt.figure(figsize=(8, 4))
sns.histplot(df["Amount"], bins=50)
plt.title("Transaction Amount Distribution")
plt.xlabel("Amount")
plt.ylabel("Frequency")
plt.savefig("outputs/amount_distribution.png")
plt.show()

# Compare transaction amounts by class
plt.figure(figsize=(6, 4))
sns.boxplot(x="Class", y="Amount", data=df)
plt.title("Transaction Amounts: Normal vs Fraud")
plt.savefig("outputs/amount_comparison.png")
plt.show()

print("\nData analysis completed successfully!")
