"""
ML Algorithms Comparison
------------------------
Compares 7 popular classification algorithms on the Breast Cancer
Wisconsin dataset (UCI / scikit-learn) and reports Accuracy, Precision,
Recall, F1-Score and ROC-AUC for each model.

Author: Janarthanan M
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

# 1. Load data -------------------------------------------------------------
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target          # target: 0 = malignant, 1 = benign
print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features")
print(y.value_counts().rename({0: "malignant", 1: "benign"}))

# 2. Train / test split ----------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Models ----------------------------------------------------------------
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Naive Bayes": GaussianNB(),
}

# 4. Train + evaluate ------------------------------------------------------
rows = []
for name, model in models.items():
    cv = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy").mean()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    rows.append({
        "Model": name,
        "CV Accuracy (5-fold)": round(cv, 4),
        "Test Accuracy": round(accuracy_score(y_test, pred), 4),
        "Precision": round(precision_score(y_test, pred), 4),
        "Recall": round(recall_score(y_test, pred), 4),
        "F1-Score": round(f1_score(y_test, pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, proba), 4),
    })
    print(name, rows[-1])

results = pd.DataFrame(rows).sort_values("F1-Score", ascending=False)
results.to_csv("results/model_comparison.csv", index=False)

# 5. Charts ----------------------------------------------------------------
sns.set_theme(style="whitegrid")
plot_df = results.melt(id_vars="Model",
                        value_vars=["Test Accuracy", "F1-Score", "ROC-AUC"],
                        var_name="Metric", value_name="Score")
plt.figure(figsize=(11, 6))
sns.barplot(data=plot_df, x="Score", y="Model", hue="Metric")
plt.xlim(0.85, 1.0); plt.title("ML Algorithms Comparison - Breast Cancer Classification")
plt.tight_layout(); plt.savefig("images/model_comparison.png", dpi=150); plt.close()

best_name = results.iloc[0]["Model"]
best = models[best_name]
cm = confusion_matrix(y_test, best.predict(X_test))
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["malignant", "benign"], yticklabels=["malignant", "benign"])
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.title(f"Confusion Matrix - {best_name} (best F1)")
plt.tight_layout(); plt.savefig("images/confusion_matrix_best_model.png", dpi=150); plt.close()

if hasattr(best, "feature_importances_"):
    imp = pd.Series(best.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
    plt.figure(figsize=(9, 5))
    sns.barplot(x=imp.values, y=imp.index)
    plt.title(f"Top 10 Feature Importances - {best_name}"); plt.xlabel("Importance")
    plt.tight_layout(); plt.savefig("images/feature_importance.png", dpi=150); plt.close()

print("\nBest model by F1-Score:", best_name)
print(results.to_string(index=False))
