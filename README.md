# ML Algorithms Comparison — Breast Cancer Classification

Comparing 7 popular Machine Learning classification algorithms on the
**Breast Cancer Wisconsin dataset** (569 samples, 30 features) to see which
model best separates malignant vs benign tumours.

## Algorithms compared
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- SVM (RBF kernel)
- K-Nearest Neighbours (KNN)
- Naive Bayes

## Approach
1. Loaded the dataset (`data/breast_cancer.csv`, from UCI via scikit-learn).
2. Stratified 80/20 train-test split.
3. Feature scaling (StandardScaler) inside pipelines for Logistic Regression, SVM and KNN.
4. Evaluated every model with 5-fold cross-validation plus test-set
   Accuracy, Precision, Recall, F1-Score and ROC-AUC.

## Results
| Model | CV Accuracy | Test Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9802 | 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9954 |
| SVM (RBF) | 0.9714 | 0.9825 | 0.9861 | 0.9861 | 0.9861 | 0.9950 |
| Gradient Boosting | 0.9582 | 0.9561 | 0.9467 | 0.9861 | 0.9660 | 0.9907 |
| KNN | 0.9670 | 0.9561 | 0.9589 | 0.9722 | 0.9655 | 0.9788 |
| Random Forest | 0.9582 | 0.9474 | 0.9583 | 0.9583 | 0.9583 | 0.9937 |
| Naive Bayes | 0.9363 | 0.9386 | 0.9452 | 0.9583 | 0.9517 | 0.9878 |
| Decision Tree | 0.9099 | 0.9123 | 0.9559 | 0.9028 | 0.9286 | 0.9157 |

**Key takeaway:** Simple, well-scaled linear models (Logistic Regression, SVM)
beat tree ensembles on this clean, low-dimensional dataset — the "best"
algorithm depends on the data, not on complexity. A single Decision Tree
overfits and performs worst.

![Model comparison](images/model_comparison.png)
![Confusion matrix](images/confusion_matrix_best_model.png)

## How to run
```bash
pip install -r requirements.txt
python src/ml_algorithms_comparison.py
```
Outputs are saved to `results/model_comparison.csv` and `images/`.

## Tech stack
Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn

---
**Janarthanan M** · Data Analyst | Python | SQL | Power BI | Excel
LinkedIn: https://www.linkedin.com/in/mjanarthanan · GitHub: https://github.com/janarthanan-lang
