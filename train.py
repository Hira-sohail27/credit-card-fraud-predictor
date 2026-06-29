import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
import joblib 

# 1. LOAD DATA
print("--- Step 1: Loading Data ---")
df = pd.read_csv(r"D:\New folder\Credit_Card_Fraud_Detection\creditcard.csv")
print(f"Dataset Shape: {df.shape}")
print("\nClass Distribution (0 = Normal, 1 = Fraud):")
print(df['Class'].value_counts())
# 2. SPLIT DATA AND TRAIN MODEL
print("\n--- Step 2: Training Model (Isme 1-2 minute lag sakte hain)... ---")
X = df.drop(columns=['Class'])
y = df['Class']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Model Train karna
model = RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=-1) # Jaldi train karne ke liye n_estimators kam rakha hai
model.fit(X_train_scaled, y_train)
print("Model trained successfully!")

# 3. SAVE THE MODEL FILES
print("\n--- Step 3: Saving Model Files... ---")
joblib.dump(model, 'random_forest_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("🎉 SUCCESS: 'random_forest_model.pkl' aur 'scaler.pkl' ban chuki hain!")