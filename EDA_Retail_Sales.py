import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/retail_sales_dataset.csv")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())
df.drop_duplicates(inplace=True)

df['Date'] = pd.to_datetime(df['Date'])
print("\nDate column converted successfully")

print("\nDescriptive Statistics:")
print(df.describe())

print("\nSales Mean:", df['Total Amount'].mean())
print("Sales Median:", df['Total Amount'].median())
print("Sales Standard Deviation:", df['Total Amount'].std())

df['Month'] = df['Date'].dt.month

monthly_sales = df.groupby('Month')['Total Amount'].sum()

plt.figure(figsize=(10,5))
plt.plot(monthly_sales, marker='o')
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.grid(True)
plt.show()

category_sales = df.groupby('Product Category')['Total Amount'].sum()

plt.figure(figsize=(8,5))
category_sales.plot(kind='bar')
plt.title("Sales by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Total Sales")
plt.show()

gender_sales = df.groupby('Gender')['Total Amount'].sum()

plt.figure(figsize=(6,6))
gender_sales.plot(kind='pie', autopct='%1.1f%%')
plt.title("Sales Distribution by Gender")
plt.ylabel("")
plt.show()

sns.scatterplot(x='Age', y='Total Amount', data=df)
plt.title("Age vs Total Spending")
plt.show()

plt.figure(figsize=(8,6))
sns.heatmap(
    df[['Age', 'Quantity', 'Price per Unit', 'Total Amount']].corr(),
    annot=True,
    cmap='coolwarm'
)
plt.title("Correlation Heatmap")
plt.show()