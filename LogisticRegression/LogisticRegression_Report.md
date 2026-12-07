# Logistic Regression Model — Preliminary Report

## 1. Overview & Data Split
A **Logistic Regression** classifier was developed as the third model alongside the team's CNN and SVM models for binary waste classification (`organic` vs. `recyclable`) on **24,705** images (`13,880` organic, `10,825` recyclable). Using stratified splitting (`random_state=42`), the dataset was divided into **80% training** (`19,764`), **10% validation** (`2,470`), and **10% testing** (`2,471`).

## 2. Feature Extraction & Dimensionality Reduction
Each image was resized to `128x128` to extract **1,780** features:
- **Color:** per-channel RGB mean and standard deviation (`6` features).
- **Shape:** Histogram of Oriented Gradients (`HOG`, `9` orientations, `16x16` pixels per cell, `2x2` cells per block).
- **Texture:** uniform Local Binary Patterns (`LBP`, `P=8`, `R=1`, `10` bins).

Inside a `scikit-learn` `Pipeline`, features were standardized with `StandardScaler` and reduced using `PCA` retaining **95% variance** (`504` principal components).

## 3. Hyperparameter Tuning & Test Results
Tuning regularization parameter `C` over `{0.01, 0.1, 1.0, 10.0}` on the validation set selected **`C = 1.0`** (`Val F1 = 0.7754`). Final model fitting took **8.643 seconds**, and inference on all `2,471` test images took **0.1856 seconds**.

| Metric | Value |
| :--- | :--- |
| **Test Accuracy** | `0.7985` (`79.85%`) |
| **Test Precision (recyclable)** | `0.7964` |
| **Test Recall (recyclable)** | `0.7258` |
| **Test F1-score (recyclable)** | `0.7594` |
| **Test ROC-AUC** | `0.8726` |

### Confusion Matrix
- **True Organic:** `1,187` | **False Recyclable:** `201`
- **False Organic:** `297` | **True Recyclable:** `786`
