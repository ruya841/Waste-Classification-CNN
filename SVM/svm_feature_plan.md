# Waste Classification: SVM on Hand-Crafted Features with Dimensionality Reduction

**Task:** binary classification of waste images (organic vs recyclable)
**Dataset:** 25,077 images (13,966 organic, 11,111 recyclable)
**Approach:** Route A, hand-crafted features, then dimensionality reduction, then SVM
**Baseline to compare against:** the existing CNN (3 Conv2D layers, Adam, binary cross-entropy)

---

## 1. Core logic

An SVM works best when each example is a compact, meaningful feature vector. Raw pixels (150×150×3 = 67,500 values) are neither. So the work is split in two:

1. **Feature extraction** turns each image into a vector describing color, shape and texture.
2. **SVM** finds the maximum-margin hyperplane between the two classes in that feature space.

Dimensionality reduction sits between the two to remove noise and redundancy and to speed up training.

---

## 2. Pipeline overview

```
clean data -> split (train/val/test) -> extract features
-> StandardScaler (fit on train) -> reduce dimensions (fit on train)
-> SVM with grid search (5-fold CV) -> evaluate once on test -> compare with CNN
```

**Golden rule:** everything learned from data (scaler, PCA, feature selection, hyperparameters) is fit on the **training set only**. Use a scikit-learn `Pipeline` so this also holds inside cross-validation.

---

## 3. Step-by-step plan

### Step 1: Clean the data
- Run the duplicate and corruption audit (SHA-256 hashing, `Image.verify()`).
- Remove exact duplicates and unreadable files.
- Manually check a sample of labels.
- Check for identical files labeled with different classes.

### Step 2: Split the data
- 80% train, 10% validation, 10% test.
- Stratified, `random_state=42`.
- **Use the same split as the CNN** so the comparison is fair.
- Split **before** any fitting.

### Step 3: Extract features (Route A)

Resize every image to the same size first, otherwise the HOG vectors will have different lengths.

| Feature | Computed on | What it captures | Approx. values per image |
|---|---|---|---|
| Color histogram | HSV image | Color distribution | 24 (8 bins x 3 channels) or 512 (joint) |
| HOG | Grayscale | Edge direction and shape | ~10,404 at 150x150 with default settings |
| LBP histogram | Grayscale | Surface texture | 10 (global) or ~160 (4x4 grid) |

- Concatenate into one vector per image (about 10,400 values).
- Normalize the histograms (divide by pixel count).
- **Balance the blocks:** HOG would be ~99.7% of the columns, so it would dominate the SVM's distances and margin. Fix it in three stages so every feature type has a comparable effect and the total dimensionality drops:
  1. **Shrink HOG at the source.** Compute HOG on a 128x128 grayscale image with 16x16-pixel cells (or 64x64 with 8x8 cells). With 9 orientations and 2x2-cell blocks this gives 7 x 7 blocks x 36 = **1,764 values** instead of ~10,404.
  2. **Reduce the HOG block separately with PCA.** Standardize the HOG columns, then fit PCA on the training set only and keep enough components for ~95% variance (typically about 100-200). Treat the number of components as a hyperparameter tuned by cross-validation.
  3. **Weight each block equally.** After standardizing, every column has variance 1, so a block's total influence is proportional to its number of columns. Divide each block by the square root of its column count so that color, HOG and LBP each contribute the same total variance. Optionally multiply each block by a weight (e.g., 0.5, 1, 2) and tune these weights in cross-validation.
  - Give color and LBP a small spatial grid (e.g., 2x2 regions) only if they perform poorly alone. They stay small, so they are not reduced.
  - **Resulting size:** about 150 (HOG after PCA) + 24 (color) + 160 (LBP) = **~330 features per image**, down from ~10,400, with the three feature types in balance.
  - Everything is fit on the training set only. Implement it with a `ColumnTransformer` (one `StandardScaler` + `PCA` pipeline for HOG, `StandardScaler` for the other blocks), followed by the block weighting step and the SVM, all inside one `Pipeline`.

### Step 4: Scale the features
- `StandardScaler`, fit on train only, applied to validation and test.
- Required because the SVM is sensitive to scale and the feature blocks have different ranges.

### Step 5: Reduce dimensions

| Method | Type | Role in this project |
|---|---|---|
| **PCA** | Unsupervised extraction | **Main method** |
| Filter selection (variance threshold, ANOVA F-test, mutual information) | Feature selection | Comparison |
| Embedded selection (L1 `LinearSVC` or L1 logistic regression) | Feature selection | Comparison |
| RFE (wrapper) | Feature selection | Optional, run on a subset (expensive) |
| PCA then LDA | Supervised extraction | Baseline (gives only k-1 = 1 dimension for 2 classes) |
| Kernel PCA | Non-linear extraction | Optional, subset only (n x n matrix) |

**PCA details**
1. Standardize, covariance, eigen-decomposition, project.
2. Plot **cumulative explained variance** (lambda_i / sum of lambda).
3. Try `PCA(n_components=0.95)`, then treat `n_components` as a hyperparameter (e.g., 50, 100, 200, 500) tuned by cross-validation.
4. Use `svd_solver='randomized'` for speed, or `IncrementalPCA` if memory is limited.

**LDA caveat:** with 2 classes it yields one dimension, and S_W may be singular when features exceed samples. Use PCA first, or `shrinkage='auto'`.

### Step 6: Train the SVM
- Start with a **linear SVM** (fast baseline), then **RBF kernel**.
- Hyperparameters:
  - **C:** margin-violation penalty. Large C gives a narrow margin (low bias, high variance). Small C gives a wide margin (high bias, low variance).
  - **gamma** (RBF): large gives wiggly, overfit boundaries, small gives smoother ones.
- `class_weight='balanced'` because of the class imbalance.
- Tune with **grid search + 5-fold CV on the training set** (e.g., C in {0.1, 1, 10, 100}, gamma in {'scale', 0.01, 0.001}).
- If RBF training is too slow, do the search on a subset or use `LinearSVC`.

### Step 7: Evaluate on the test set (once)
- Accuracy
- Precision, recall, F1
- Confusion matrix
- ROC curve and AUC (use `decision_function` scores)
- Training time and prediction time
- Number of support vectors

### Step 8: Analyze and compare
- Compare with the CNN on the same test set (accuracy, F1, time, complexity).
- Inspect misclassified images (messy backgrounds, mislabeled data, ambiguous objects).
- Check the support-vector count: a high fraction means the classes overlap heavily.
- Discuss SVM limitations: tuning cost, hard to interpret, poor scaling with sample count.

---

## 4. Experiments to run

### Ablation on feature types

| Features used | CV F1 | Test F1 |
|---|---|---|
| Color only | | |
| HOG only | | |
| LBP only | | |
| Color + HOG | | |
| All three | | |

### Comparison of reduction methods (same SVM)

| Setup | n features | CV accuracy / F1 | Train time | Predict time |
|---|---|---|---|---|
| No reduction | ~10,000 | | | |
| PCA (95% variance) | | | | |
| PCA (best n from CV) | | | | |
| Filter selection (top k) | | | | |
| L1 embedded selection | | | | |
| PCA then LDA | 1 | | | |

### Plots to produce
- Cumulative explained variance vs number of components
- CV score vs `n_components`
- 2D PCA scatter colored by class
- ROC curves (SVM variants vs CNN)
- Confusion matrices

---

## 5. Code skeleton

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

pipe = Pipeline([
    ("scale", StandardScaler()),
    ("pca", PCA(svd_solver="randomized", random_state=42)),
    ("svm", SVC(kernel="rbf", class_weight="balanced")),
])

param_grid = {
    "pca__n_components": [50, 100, 200, 500],
    "svm__C": [0.1, 1, 10],
    "svm__gamma": ["scale", 0.001],
}

search = GridSearchCV(pipe, param_grid, cv=5, scoring="f1", n_jobs=-1)
search.fit(X_train, y_train)   # test set stays untouched
```

To compare other reducers, swap the `"pca"` step for `SelectKBest(f_classif)` or `LinearDiscriminantAnalysis`.

---

## 6. Pitfalls to avoid

- **Data leakage:** fitting the scaler, PCA or hyperparameters using validation or test data.
- **Duplicates across splits**, which inflate test accuracy.
- **Forgetting to scale** the features.
- **Tuning on the test set** instead of using CV or the validation set.
- **Different splits** for different models.
- **Reporting accuracy only** on imbalanced data.
- **Mismatched image sizes**, which give HOG vectors of different lengths.

---

## 7. Checklist

- [ ] Data cleaned (duplicates, corrupted files, label check)
- [ ] Stratified 80/10/10 split saved and shared with the CNN
- [ ] Feature extraction function written and tested on one image
- [ ] Features extracted for all splits, saved to disk
- [ ] Scaler fit on train only
- [ ] PCA explained-variance plot made
- [ ] Linear SVM baseline trained
- [ ] RBF SVM tuned with grid search and 5-fold CV
- [ ] Feature-type ablation done
- [ ] Reduction-method comparison done
- [ ] Final test evaluation (accuracy, precision, recall, F1, ROC/AUC)
- [ ] Comparison with CNN and error analysis written up
