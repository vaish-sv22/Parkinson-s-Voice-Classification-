
# Parkinsons_voice_classification.py
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,f1_score, roc_auc_score, confusion_matrix, classification_report)
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1) Load data ------------------------------------------------------------
# Replace this URL with local path 'parkinsons.data' if you have it locally.
#url = "https://raw.githubusercontent.com/selva86/datasets/master/parkinsons.csv"
df = pd.read_csv("parkinsons.data")

# Quick peek
print(df.shape)
print(df.columns.tolist())
print(df['status'].value_counts())   # target distribution

# --- 2) Prepare X, y ---------------------------------------------------------
X = df.drop(columns=['name', 'status'], errors='ignore')  # drop 'name' if present
y = df['status']

# If 'name' not present in some mirrors, adjust accordingly (we already used errors='ignore').

# Train-test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- 3) Baseline EDA (optional visual) -------------------------------------
# Correlation heatmap - small checks
plt.figure(figsize=(10, 8))
sns.heatmap(X_train.corr().abs(), cmap='viridis', cbar=False)
plt.title('Feature absolute correlation (train)')
plt.tight_layout()
plt.show()

# --- 4) Build pipelines & models -------------------------------------------
models = {
    "LogisticRegression": Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=1000))]),
    "SVM (RBF)": Pipeline([('scaler', StandardScaler()), ('clf', SVC(probability=True))]),
    "RandomForest": Pipeline([('scaler', StandardScaler()), ('clf', RandomForestClassifier(n_estimators=200, random_state=42))])
}

# Cross-validated scores (stratified)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}
for name, pipe in models.items():
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='roc_auc')
    print(f"{name} CV ROC AUC: mean={scores.mean():.3f}, std={scores.std():.3f}")
    results[name] = scores

# --- 5) Fit best model on train and evaluate on test -------------------------
# Here choose RandomForest (often a good baseline). You can pick the one with best CV ROC AUC.
best = models['RandomForest']
best.fit(X_train, y_train)
y_pred = best.predict(X_test)
y_proba = best.predict_proba(X_test)[:, 1]

# Metrics
print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("Test Precision:", precision_score(y_test, y_pred))
print("Test Recall:", recall_score(y_test, y_pred))
print("Test F1:", f1_score(y_test, y_pred))
print("Test ROC AUC:", roc_auc_score(y_test, y_proba))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion matrix plot
#cm = confusion_matrix(y_test, y_pred)
#sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Healthy','PD'], yticklabels=['Healthy','PD'])
#plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.title('Confusion Matrix (test)')
#plt.show()

# --- 6) Feature importance (permutation importance provides model-agnostic insight) ---
r = permutation_importance(best, X_test, y_test, n_repeats=30, random_state=42, n_jobs=-1)
importance_df = pd.DataFrame({'feature': X.columns, 'importance_mean': r.importances_mean})
importance_df = importance_df.sort_values('importance_mean', ascending=False).reset_index(drop=True)
print(importance_df.head(15))

plt.figure(figsize=(8,6))
sns.barplot(x='importance_mean', y='feature', data=importance_df.head(15))
plt.title('Top 15 features by permutation importance (test)')
plt.tight_layout()
plt.show()

# --- 7) Save model (optional) ------------------------------------------------
# from joblib import dump
# dump(best, "parkinsons_rf.joblib")
from sklearn.metrics import confusion_matrix

# Predictions already computed
y_pred = best.predict(X_test)

# Confusion matrix as numbers
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix (as array):\n", cm)

# If you also want clearer labels:
print(f"\nTrue Negatives: {cm[0,0]}")
print(f"False Positives: {cm[0,1]}")
print(f"False Negatives: {cm[1,0]}")
print(f"True Positives: {cm[1,1]}")

# Optional: visualization (heatmap)
import seaborn as sns
import matplotlib.pyplot as plt

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Healthy','PD'],
            yticklabels=['Healthy','PD'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

from joblib import dump

dump(best, "parkinsons_model.pkl")
print("Model saved successfully as parkinsons_model.pkl")