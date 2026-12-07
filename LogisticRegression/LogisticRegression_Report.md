# Logistic Regression Model — Final Report

## 1. Overview & Data Split
A **Logistic Regression** classifier was implemented as a classical linear baseline alongside the team's CNN and SVM models for binary waste classification (`organic` vs. `recyclable`) on **24,705** images (`13,880` organic and `10,825` recyclable). Using stratified splitting (`random_state=42`), the dataset was divided into:
- **Training set:** 80% (`19,764` images)
- **Validation set:** 10% (`2,470` images)
- **Test set:** 10% (`2,471` images: `1,388` organic and `1,083` recyclable)

## 2. Feature Extraction & Dimensionality Reduction
Each image was resized to `128x128` to extract **1,780** hand-crafted features combining:
- **Color features:** per-channel RGB mean and standard deviation (`6` features).
- **Shape / edge features:** Histogram of Oriented Gradients (`HOG` with `9` orientations, `16x16` pixels per cell, and `2x2` cells per block).
- **Texture features:** uniform Local Binary Patterns (`LBP` histogram with `P=8`, `R=1`, `10` bins).

Inside a `scikit-learn` `Pipeline`, features were standardized using `StandardScaler` and reduced with `PCA` retaining **95% of variance**, reducing dimensionality from `1,780` to **504** principal components.

## 3. Model Selection & Runtime
Evaluating regularization values `C` in `{0.01, 0.1, 1.0, 10.0}` on the validation set selected **`C = 1.0`** (`Val F1 = 0.7754`). Once features were extracted, fitting the final `LogisticRegression` pipeline took **8.643 seconds**, and inference on all `2,471` test images took **0.1856 seconds**.

## 4. Test Evaluation Results
On the held-out test set (`2,471` images), the model achieved the following overall and per-class results:

| Metric / Class | Value |
| :--- | :--- |
| **Test Accuracy** | `0.7985` (`79.85%`) |
| **Test Precision (recyclable)** | `0.7964` |
| **Test Recall (recyclable)** | `0.7258` |
| **Test F1-score (recyclable)** | `0.7594` |
| **Test ROC-AUC** | `0.8726` |
| **Organic (`0`) — Precision / Recall / F1** | `0.80` / `0.86` / `0.83` (`support = 1,388`) |
| **Recyclable (`1`) — Precision / Recall / F1** | `0.80` / `0.73` / `0.76` (`support = 1,083`) |

![Logistic Regression Evaluation Metrics](evaluation_metrics.png)

## 5. Confusion Matrix
The confusion matrix on the test set (`[[1187, 201], [297, 786]]`) shows:
- **True Organic (`TN`):** `1,187` images correctly classified as `organic`
- **False Recyclable (`FP`):** `201` `organic` images misclassified as `recyclable`
- **False Organic (`FN`):** `297` `recyclable` images misclassified as `organic`
- **True Recyclable (`TP`):** `786` images correctly classified as `recyclable`

![Logistic Regression Confusion Matrix](confusion_matrix.png)
