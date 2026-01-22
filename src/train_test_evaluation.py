import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)

# --------------------------------
# Load Dataset
# --------------------------------
df = pd.read_csv("../dataset/heart.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# --------------------------------
# Features & Target
# --------------------------------
X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

# --------------------------------
# Encode categorical columns
# --------------------------------
categorical_cols = X.select_dtypes(include="object").columns

encoder = LabelEncoder()
for col in categorical_cols:
    X[col] = encoder.fit_transform(X[col])

# --------------------------------
# Feature Scaling
# --------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --------------------------------
# Train–Test Split
# --------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

print("Training samples:", X_train.shape[0])
print("Testing samples :", X_test.shape[0])

# --------------------------------
# Model Training
# --------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# --------------------------------
# Prediction
# --------------------------------
y_pred = model.predict(X_test)

# --------------------------------
# Evaluation
# --------------------------------
print("\nAccuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
