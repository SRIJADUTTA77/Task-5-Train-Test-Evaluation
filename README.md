# Task 5: Train–Test–Evaluation

AI & ML Internship – Elevate Labs (MSME, Govt. of India)

---

## 📌 Objective

The objective of this task is to implement the complete **machine learning training and evaluation pipeline**, including:

- Train–test data splitting
- Feature encoding
- Feature scaling
- Model training
- Model evaluation using performance metrics

---

## 📊 Dataset Used

**Heart Disease Dataset**

Source:  
https://raw.githubusercontent.com/plotly/datasets/master/heart.csv

---

## 📁 Project Structure

Task-5-Train-Test-Evaluation/
│
├── dataset/
│ └── heart.csv
│
├── src/
│ └── train_test_evaluation.py
│
├── outputs/
│ └── (optional saved results)
│
├── .gitignore
└── README.md

---

## ⚙️ Libraries Used

- pandas
- numpy
- scikit-learn

---

## 🔍 Steps Performed

### 1️⃣ Load Dataset
- Loaded heart disease dataset using pandas
- Verified dataset shape and columns

### 2️⃣ Feature & Target Separation
- **Features (X)** → all columns except `HeartDisease`
- **Target (y)** → `HeartDisease`

### 3️⃣ Categorical Encoding
- Converted categorical variables using **LabelEncoder**

### 4️⃣ Feature Scaling
- Applied **StandardScaler** for normalization

### 5️⃣ Train–Test Split
- 80% training data
- 20% testing data
- `random_state = 42`

### 6️⃣ Model Training
- Algorithm used: **Logistic Regression**

### 7️⃣ Model Evaluation
Evaluated model performance using:

- Accuracy
- Precision
- Recall
- Confusion Matrix
- Classification Report

---

## ✅ Results

Training samples : 734
Testing samples : 184

Accuracy : 0.85
Precision : 0.91
Recall : 0.82


### Confusion Matrix


[[68 9]
[19 88]]


### Classification Report

| Class | Precision | Recall | F1-score |
|------|-----------|--------|----------|
| 0 | 0.78 | 0.88 | 0.83 |
| 1 | 0.91 | 0.82 | 0.86 |

---

## 📈 Conclusion

- Logistic Regression achieved **~85% accuracy**
- Balanced precision and recall indicate good generalization
- The pipeline successfully prepares data for real-world ML deployment

---

## 🚀 How to Run

```bash
cd src
python train_test_evaluation.py
