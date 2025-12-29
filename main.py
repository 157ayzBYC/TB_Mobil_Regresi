import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv("quikr_car.csv")
df.columns = [c.strip() for c in df.columns]

print("HEAD 10 (RAW)")
print(df.head(10).to_string(index=False))

print("\nINFO (RAW)")
print(df.info())

print("\nSHAPE (RAW)", df.shape)

print("\nMISSING % (RAW)")
print((df.isna().mean() * 100).sort_values(ascending=False).round(2).to_string())

df["Price"] = df["Price"].astype(str).str.replace(",", "", regex=False).str.strip()
df["Price"] = df["Price"].replace("Ask For Price", np.nan)
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

df["Year"] = pd.to_numeric(df["Year"], errors="coerce")

df["Kms driven"] = df["Kms driven"].astype(str).str.replace(",", "", regex=False)
df["Kms driven"] = df["Kms driven"].str.replace(r"[^0-9.]", "", regex=True)
df["Kms driven"] = pd.to_numeric(df["Kms driven"], errors="coerce")

for c in ["Fuel_type", "Company name", "Name of car"]:
    df[c] = df[c].astype("string").str.strip()

df_clean = df.dropna(subset=["Price", "Year", "Kms driven", "Fuel_type", "Company name", "Name of car"]).copy()

print("\nSHAPE (CLEAN)", df_clean.shape)
print("\nHEAD 10 (CLEAN)")
print(df_clean.head(10).to_string(index=False))

plt.figure()
sns.histplot(df_clean["Price"], bins=40, kde=True)
plt.title("Histogram Price")
plt.tight_layout()
plt.show()

print("\nSkewness Price:", round(df_clean["Price"].skew(), 4))

plt.figure()
sns.boxplot(x=df_clean["Price"])
plt.title("Boxplot Price")
plt.tight_layout()
plt.show()

corr = df_clean[["Price", "Year", "Kms driven"]].corr()
plt.figure()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Heatmap Korelasi")
plt.tight_layout()
plt.show()

print("\nKorelasi ke Price")
print(corr["Price"].sort_values(ascending=False).round(3).to_string())

df_encoded = pd.get_dummies(df_clean, columns=["Fuel_type", "Company name"], drop_first=True)
X = df_encoded.drop(columns=["Price", "Name of car"])
y = df_encoded["Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)

print("\nR-squared:", round(r2, 3))
