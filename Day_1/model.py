import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv('house_prices.csv')

def convert_amount(val):
    if pd.isna(val):
        return None
    if 'Lac' in val:
        return float(val.replace(' Lac', '')) * 100000
    if 'Cr' in val:
        return float(val.replace(' Cr', '')) * 10000000
    return None

df['Amount_numeric'] = df['Amount(in rupees)'].apply(convert_amount)
df = df.dropna(subset=['Amount_numeric'])
threshold = df['Amount_numeric'].quantile(0.95)
df = df[df['Amount_numeric'] < threshold]

df['Carpet Area'] = df['Carpet Area'].str.extract(r'(\d+)').astype(float)
df['Bathroom'] = pd.to_numeric(df['Bathroom'], errors='coerce')
df['Balcony'] = pd.to_numeric(df['Balcony'], errors='coerce')
df = df[df['Carpet Area'] < 10000]

ownership_dummies = pd.get_dummies(df['Ownership'], prefix='Ownership')
furnishing_dummies = pd.get_dummies(df['Furnishing'], prefix='Furnishing')

top_15_cities = df['location'].value_counts().head(15).index.tolist()
df['location_grouped'] = df['location'].apply(lambda x: x if x in top_15_cities else 'Other')
location_dummies = pd.get_dummies(df['location_grouped'], prefix='city', drop_first=True)

df_enhanced = df[['Carpet Area', 'Bathroom', 'Balcony', 'Amount_numeric']].copy()
df_enhanced = pd.concat([df_enhanced, ownership_dummies, furnishing_dummies, location_dummies], axis=1)
df_enhanced = df_enhanced.dropna()

X = df_enhanced.drop('Amount_numeric', axis=1)
y = df_enhanced['Amount_numeric']

mask = y < 70000000
X = X[mask]
y = y[mask]

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_val)
mae = mean_absolute_error(y_val, y_pred)
r2 = r2_score(y_val, y_pred)