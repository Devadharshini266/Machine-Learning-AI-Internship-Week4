import os
import urllib.request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

# Visual style for plots
sns.set_theme(style="whitegrid")

# ==========================================
# 1. Auto-Download & Load UCI Heart Disease Dataset
# ==========================================
script_dir = os.path.dirname(os.path.abspath(__file__))
local_csv = os.path.join(script_dir, "heart.csv")

# Official UCI Machine Learning Repository URL (Cleveland Heart Disease)
uci_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

columns = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]

if not os.path.exists(local_csv):
    print("Downloading Heart Disease UCI dataset...")
    df_raw = pd.read_csv(uci_url, header=None, names=columns, na_values="?")
    # Convert target to binary: 0 = No Heart Disease, 1 = Heart Disease
    df_raw["target"] = (df_raw["target"] > 0).astype(int)
    df_raw.to_csv(local_csv, index=False)
    print(f"Dataset saved locally to: {local_csv}")
else:
    print(f"Loading existing dataset from: {local_csv}")

df = pd.read_csv(local_csv)

print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

# ==========================================
# 2. Data Cleaning & Exploration
# ==========================================
print("\nMissing Values:\n", df.isnull().sum())
print("\nDuplicate Rows:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# Fill missing values with median
df = df.fillna(df.median(numeric_only=True))

print("\nShape after cleaning:", df.shape)
print("\nTarget Class Distribution:\n", df["target"].value_counts())

# Correlation Heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Feature Correlation Heatmap - Heart Disease UCI")
plt.tight_layout()
plt.savefig(os.path.join(script_dir, "correlation_heatmap.png"), dpi=300)
plt.show()

# ==========================================
# 3. Feature Encoding & Train-Test Split
# ==========================================
X = df.drop("target", axis=1)
y = df["target"]

categorical_cols = [col for col in ["cp", "restecg", "slope", "thal"] if col in X.columns]
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==========================================
# 4. Feature Scaling
# ==========================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 5. Train Models
# ==========================================
# Model 1: Logistic Regression
log_reg = LogisticRegression(random_state=42, max_iter=1000)
log_reg.fit(X_train_scaled, y_train)
y_pred_lr = log_reg.predict(X_test_scaled)
y_prob_lr = log_reg.predict_proba(X_test_scaled)[:, 1]

# Model 2: Decision Tree
dt_clf = DecisionTreeClassifier(max_depth=4, random_state=42)
dt_clf.fit(X_train_scaled, y_train)
y_pred_dt = dt_clf.predict(X_test_scaled)
y_prob_dt = dt_clf.predict_proba(X_test_scaled)[:, 1]

# ==========================================
# 6. Model Evaluation
# ==========================================
def evaluate_model(name, y_true, y_pred, y_prob):
    print(f"\n{'='*42}")
    print(f" {name} Evaluation")
    print(f"{'='*42}")
    print(f"Accuracy  : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision : {precision_score(y_true, y_pred):.4f}")
    print(f"Recall    : {recall_score(y_true, y_pred):.4f}")
    print(f"F1-Score  : {f1_score(y_true, y_pred):.4f}")
    print(f"ROC-AUC   : {roc_auc_score(y_true, y_prob):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

evaluate_model("Logistic Regression", y_test, y_pred_lr, y_prob_lr)
evaluate_model("Decision Tree", y_test, y_pred_dt, y_prob_dt)

# ==========================================
# 7. Confusion Matrix Visualization
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

cm_lr = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(
    cm_lr, annot=True, fmt="d", cmap="Blues", ax=axes[0],
    xticklabels=["No Disease", "Disease"],
    yticklabels=["No Disease", "Disease"]
)
axes[0].set_title("Confusion Matrix: Logistic Regression")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

cm_dt = confusion_matrix(y_test, y_pred_dt)
sns.heatmap(
    cm_dt, annot=True, fmt="d", cmap="Greens", ax=axes[1],
    xticklabels=["No Disease", "Disease"],
    yticklabels=["No Disease", "Disease"]
)
axes[1].set_title("Confusion Matrix: Decision Tree")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")

plt.tight_layout()
plt.savefig(os.path.join(script_dir, "confusion_matrices.png"), dpi=300)
plt.show()

# ==========================================
# 8. ROC Curve Visualization
# ==========================================
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
auc_lr = roc_auc_score(y_test, y_prob_lr)

fpr_dt, tpr_dt, _ = roc_curve(y_test, y_prob_dt)
auc_dt = roc_auc_score(y_test, y_prob_dt)

plt.figure(figsize=(8, 6))
plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {auc_lr:.3f})", linewidth=2)
plt.plot(fpr_dt, tpr_dt, label=f"Decision Tree (AUC = {auc_dt:.3f})", linewidth=2)
plt.plot([0, 1], [0, 1], "k--", label="Random Classifier (AUC = 0.500)")

plt.title("ROC Curve Comparison: Heart Disease Prediction")
plt.xlabel("False Positive Rate (1 - Specificity)")
plt.ylabel("True Positive Rate (Recall)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(script_dir, "roc_curve.png"), dpi=300)
plt.show()

print("\nAll done! Files saved in your project folder:")
print(" - heart.csv")
print(" - correlation_heatmap.png")
print(" - confusion_matrices.png")
print(" - roc_curve.png")
