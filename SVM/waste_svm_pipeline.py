"""
===============================================================================
Waste Classification (organic vs recyclable)
SVM on hand-crafted image features, with dimensionality reduction
===============================================================================

WHAT THIS SCRIPT DOES
---------------------
1. Downloads the Kaggle dataset with kagglehub and lists every image + label.
2. Audits the data: unreadable/corrupted files, exact duplicates (SHA-256),
   and identical images that carry different labels.
3. Splits the cleaned data 80% train / 10% validation / 10% test (stratified,
   random_state=42, same recipe as the CNN code) and saves the split to disk.
4. Extracts three kinds of hand-crafted features from every image:
        - color histogram (HSV)            ->   24 values
        - HOG (shape / edge directions)    -> 1764 values
        - LBP (texture), 4x4 spatial grid  ->  160 values
5. Builds ONE scikit-learn Pipeline that, using the TRAINING data only:
        - standardizes each feature block,
        - reduces the HOG block with PCA,
        - weights the blocks so none of them dominates,
        - trains an RBF-kernel SVM.
6. Tunes PCA size, block weight, C and gamma with 5-fold cross-validation.
7. Compares feature types and reduction methods on the validation set
   (ablation study).
8. Evaluates the final model ONCE on the test set (accuracy, precision,
   recall, F1, ROC-AUC, confusion matrix, support vectors, timing).
9. Saves plots, metrics, the trained model and the split.

THE GOLDEN RULE (avoiding data leakage)
---------------------------------------
Anything that is LEARNED from data (scaler mean/std, PCA directions, block
variances, SVM parameters, hyperparameters) is fitted on the training set only.
That is why all of it lives inside one Pipeline: during cross-validation
scikit-learn re-fits every step on each training fold and only transforms the
held-out fold. The test set is touched exactly once, at the very end.

INSTALL
-------
    pip install kagglehub scikit-learn scikit-image pillow pandas numpy matplotlib joblib

RUN
---
    python waste_svm_pipeline.py

The first run is the slowest (feature extraction for ~25k images). Features
are cached in OUTPUT_DIR/features.npz, so later runs skip that step.
On Windows keep the `if __name__ == "__main__":` guard at the bottom, because
joblib starts worker processes that re-import this file.
===============================================================================
"""

# =============================================================================
# 0. IMPORTS
# =============================================================================
import hashlib
import json
import os
import time
import warnings
from pathlib import Path

import joblib
import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)


# =============================================================================
# 1. CONFIGURATION  (every tunable setting is here)
# =============================================================================
RANDOM_STATE = 42                      # reproducibility (splits, PCA, CV folds)
OUTPUT_DIR = Path("svm_results")       # plots, cache, model, metrics go here
N_JOBS = -1                            # -1 = use all CPU cores
SHOW_PLOTS = False                     # True = also pop up plot windows
FORCE_RECOMPUTE_FEATURES = False       # True = ignore the cached features.npz

# --- Dataset ---------------------------------------------------------------
KAGGLE_DATASET = "sujaykapadnis/cnn-waste-classification-image-dataset"
CLASS_NAMES = ["organic", "recyclable"]
# Alphabetical order, identical to Keras' class_mode='binary' in the CNN code:
# organic -> 0, recyclable -> 1.  "Positive class" for precision/recall = recyclable.
CLASS_TO_LABEL = {name: i for i, name in enumerate(CLASS_NAMES)}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# --- Feature extraction ----------------------------------------------------
# Every image is resized to the same size first. This is REQUIRED: HOG output
# length depends on image size, and all feature vectors must have equal length.
FEATURE_IMG_SIZE = (128, 128)

COLOR_BINS = 8                         # bins per HSV channel -> 3 * 8 = 24 values

HOG_ORIENTATIONS = 9                   # gradient-direction bins
HOG_PIXELS_PER_CELL = (16, 16)         # big cells = fewer HOG values (see below)
HOG_CELLS_PER_BLOCK = (2, 2)

LBP_POINTS = 8                         # neighbours compared with the centre pixel
LBP_RADIUS = 1
LBP_GRID = (4, 4)                      # histogram per image region -> 16 * 10 = 160

# --- Modelling -------------------------------------------------------------
CV_FOLDS = 5
# Kernel SVMs scale badly with sample count, so the hyperparameter search runs
# on a stratified subsample of the training set; the final model is then
# trained on ALL training data with the best parameters found.
SEARCH_SUBSAMPLE = 6000

# Names follow scikit-learn's "<step>__<substep>__<param>" convention.
PARAM_GRID = {
    "blocks__hog__pca__n_components": [50, 100, 200],   # HOG size after PCA
    "blocks__hog__weight__weight": [0.5, 1.0],           # influence of HOG block
    "svm__C": [1, 10],                                   # margin-violation penalty
    "svm__gamma": ["scale", 0.1, 0.03],                  # RBF kernel width
}

# Ablation study (feature types / reduction methods) on the validation set.
RUN_ABLATION = True
ABLATION_TRAIN_SIZE = 8000             # None = use the full training set (slow)


# =============================================================================
# 2. FEATURE LAYOUT
# =============================================================================
# The final feature vector is [ color | HOG | LBP ] concatenated. We compute
# the size of each block so later steps can select columns by block.
def _hog_length() -> int:
    """Number of HOG values for the configured image/cell/block sizes."""
    cells_y = FEATURE_IMG_SIZE[0] // HOG_PIXELS_PER_CELL[0]
    cells_x = FEATURE_IMG_SIZE[1] // HOG_PIXELS_PER_CELL[1]
    blocks_y = cells_y - HOG_CELLS_PER_BLOCK[0] + 1
    blocks_x = cells_x - HOG_CELLS_PER_BLOCK[1] + 1
    per_block = HOG_CELLS_PER_BLOCK[0] * HOG_CELLS_PER_BLOCK[1] * HOG_ORIENTATIONS
    return blocks_y * blocks_x * per_block      # 7 * 7 * 36 = 1764


COLOR_DIM = 3 * COLOR_BINS                                  # 24
HOG_DIM = _hog_length()                                     # 1764
LBP_N_BINS = LBP_POINTS + 2                                 # "uniform" LBP -> 10 codes
LBP_DIM = LBP_GRID[0] * LBP_GRID[1] * LBP_N_BINS            # 160

BLOCK_SLICES = {
    "color": slice(0, COLOR_DIM),
    "hog": slice(COLOR_DIM, COLOR_DIM + HOG_DIM),
    "lbp": slice(COLOR_DIM + HOG_DIM, COLOR_DIM + HOG_DIM + LBP_DIM),
}
TOTAL_DIM = COLOR_DIM + HOG_DIM + LBP_DIM


# =============================================================================
# 3. DATA: DOWNLOAD, LIST, AUDIT
# =============================================================================
def download_dataset() -> str:
    """Download (or reuse the cached copy of) the Kaggle dataset."""
    path = kagglehub.dataset_download(KAGGLE_DATASET)
    print(f"Dataset folder: {path}")
    return path


def collect_images(root: str) -> pd.DataFrame:
    """
    Walk the dataset folder and label every image by the NAME OF ITS FOLDER.

    The dataset is laid out as  .../organic/organic/*.jpg  and
    .../recyclable/recyclable/*.jpg, so any image whose parent folder is called
    'organic' or 'recyclable' gets that label. This is robust to extra nesting
    levels that kagglehub may add.
    """
    rows = []
    for dirpath, _, filenames in os.walk(root):
        class_name = os.path.basename(dirpath).lower()
        if class_name not in CLASS_TO_LABEL:
            continue
        for name in filenames:
            if Path(name).suffix.lower() in IMAGE_EXTENSIONS:
                rows.append((os.path.join(dirpath, name), CLASS_TO_LABEL[class_name]))

    df = pd.DataFrame(rows, columns=["path", "label"])
    if df.empty:
        raise FileNotFoundError(
            f"No images found under '{root}' in folders named {CLASS_NAMES}."
        )
    print(f"Images found: {len(df)}")
    print(df["label"].map(dict(enumerate(CLASS_NAMES))).value_counts().to_string())
    return df


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    """
    SHA-256 of a file, read in 1 MB chunks (so big files never fill memory).
    Two files with the same hash are byte-for-byte identical, and comparing
    hashes through a dictionary/groupby is O(n), unlike comparing every pair
    of images, which is O(n^2).
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Data-quality audit.

    1. Corrupted/unreadable files  -> dropped (PIL's verify() checks structure).
    2. Exact duplicates            -> keep one copy, drop the rest. Duplicates
       are dangerous because a copy in train and another in test inflates the
       test accuracy (the model has effectively "seen" the test image).
    3. Identical files with DIFFERENT labels -> label noise; every copy is
       dropped because we cannot know which label is right.

    Only EXACT duplicates are found (same bytes). Visually similar images saved
    with other compression/size are not detected.
    """
    OUTPUT_DIR.mkdir(exist_ok=True)
    good_rows, corrupted = [], []

    for i, (path, label) in enumerate(zip(df["path"], df["label"]), start=1):
        try:
            with Image.open(path) as img:
                img.verify()
            good_rows.append((path, label, sha256_file(path)))
        except Exception as error:                      # any failure = unusable file
            corrupted.append((path, str(error)))
        if i % 2000 == 0:
            print(f"  audited {i}/{len(df)} images...")

    clean = pd.DataFrame(good_rows, columns=["path", "label", "sha256"])

    # Group files by hash; groups with more than one file are duplicates.
    keep_indices, n_removed_dup, n_conflict_groups, n_removed_conflict = [], 0, 0, 0
    for _, group in clean.groupby("sha256"):
        if len(group) == 1:
            keep_indices.append(group.index[0])
        elif group["label"].nunique() > 1:              # same image, different labels
            n_conflict_groups += 1
            n_removed_conflict += len(group)
        else:                                           # true duplicates, same label
            keep_indices.append(group.sort_values("path").index[0])
            n_removed_dup += len(group) - 1

    clean = clean.loc[sorted(keep_indices)].reset_index(drop=True)

    print("\n--- DATA AUDIT ---")
    print(f"Corrupted / unreadable files removed : {len(corrupted)}")
    print(f"Duplicate copies removed             : {n_removed_dup}")
    print(f"Conflicting-label groups (all removed): {n_conflict_groups} "
          f"({n_removed_conflict} files)")
    print(f"Images kept                          : {len(clean)}")

    pd.DataFrame(corrupted, columns=["path", "error"]).to_csv(
        OUTPUT_DIR / "audit_corrupted.csv", index=False
    )
    return clean[["path", "label"]]


# =============================================================================
# 4. TRAIN / VALIDATION / TEST SPLIT
# =============================================================================
def make_splits(df: pd.DataFrame):
    """
    80% train / 10% validation / 10% test, stratified (class ratio preserved in
    every part) and reproducible. Same two-step recipe as the CNN code.

    Role of each part:
      train      : fit everything (scaler, PCA, SVM) + cross-validation
      validation : compare design choices (ablation) without touching test
      test       : final, unbiased score, used exactly once
    NOTE: the split is saved to splits.csv so the CNN can reuse the very same
    images for a fair comparison (cleaning may change the split slightly
    compared with the CNN script, which did not remove duplicates).
    """
    idx = np.arange(len(df))
    labels = df["label"].to_numpy()

    train_idx, temp_idx = train_test_split(
        idx, test_size=0.2, random_state=RANDOM_STATE, stratify=labels
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, random_state=RANDOM_STATE, stratify=labels[temp_idx]
    )

    split_col = np.empty(len(df), dtype=object)
    split_col[train_idx], split_col[val_idx], split_col[test_idx] = "train", "val", "test"
    out = df.copy()
    out["split"] = split_col
    out.to_csv(OUTPUT_DIR / "splits.csv", index=False)

    print(f"\nSplit sizes -> train: {len(train_idx)}, "
          f"validation: {len(val_idx)}, test: {len(test_idx)}")
    return train_idx, val_idx, test_idx


# =============================================================================
# 5. FEATURE EXTRACTION  (no learning happens here -> safe to do before the split)
# =============================================================================
def color_histogram(rgb: np.ndarray) -> np.ndarray:
    """
    HSV color histogram: 8 bins for each of Hue, Saturation, Value (24 values).
    HSV separates the color itself (hue) from how vivid (saturation) and how
    bright (value) it is, which is more robust to lighting than raw RGB.
    Each histogram is divided by the pixel count so values sum to 1 and do not
    depend on image size.
    """
    hsv = rgb2hsv(rgb)                                  # all channels in [0, 1]
    parts = []
    for channel in range(3):
        hist, _ = np.histogram(hsv[..., channel], bins=COLOR_BINS, range=(0.0, 1.0))
        parts.append(hist / hist.sum())
    return np.concatenate(parts)


def hog_features(gray: np.ndarray) -> np.ndarray:
    """
    Histogram of Oriented Gradients: describes SHAPE and EDGES.
    The image is cut into cells (16x16 px); each cell stores a histogram of
    gradient directions (9 bins). Cells are grouped into overlapping 2x2 blocks
    that are normalized (L2-Hys), which makes the descriptor robust to lighting.
    Bigger cells = coarser description = fewer values (1764 instead of ~10k).
    """
    return hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        feature_vector=True,
    )


def lbp_features(gray: np.ndarray) -> np.ndarray:
    """
    Local Binary Patterns: describes surface TEXTURE.
    Each pixel is compared with its 8 neighbours and receives a code describing
    the local pattern ("uniform" method -> 10 possible codes). The image is
    split into a 4x4 grid and one normalized 10-bin histogram is made per region,
    so some spatial information survives (4*4*10 = 160 values).
    """
    gray_u8 = (gray * 255).astype(np.uint8)
    codes = local_binary_pattern(gray_u8, LBP_POINTS, LBP_RADIUS, method="uniform")

    rows, cols = LBP_GRID
    cell_h, cell_w = codes.shape[0] // rows, codes.shape[1] // cols
    parts = []
    for r in range(rows):
        for c in range(cols):
            region = codes[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w]
            hist, _ = np.histogram(region, bins=LBP_N_BINS, range=(0, LBP_N_BINS))
            parts.append(hist / hist.sum())
    return np.concatenate(parts)


def extract_features(path: str):
    """
    Full feature vector for ONE image: [color (24) | HOG (1764) | LBP (160)].
    Returns None if the image cannot be decoded (the caller drops it).
    """
    try:
        resample = getattr(Image, "Resampling", Image).BILINEAR
        with Image.open(path) as img:
            img = img.convert("RGB").resize(FEATURE_IMG_SIZE, resample)
        rgb = np.asarray(img, dtype=np.float64) / 255.0   # (128, 128, 3), range [0, 1]
        gray = rgb2gray(rgb)                              # HOG and LBP use grayscale

        vector = np.concatenate(
            [color_histogram(rgb), hog_features(gray), lbp_features(gray)]
        ).astype(np.float32)
        assert vector.shape[0] == TOTAL_DIM
        return vector
    except Exception:
        return None


def build_feature_matrix(df: pd.DataFrame):
    """
    Extract features for all images in parallel and cache them on disk.
    Returns the (possibly filtered) DataFrame, X (n_images x TOTAL_DIM), y.
    """
    cache_file = OUTPUT_DIR / "features.npz"
    if cache_file.exists() and not FORCE_RECOMPUTE_FEATURES:
        cached = np.load(cache_file, allow_pickle=True)
        if np.array_equal(cached["paths"], df["path"].to_numpy(dtype=object)):
            print(f"\nLoaded cached features from {cache_file}")
            return df, cached["X"], cached["y"]
        print("\nCache does not match the current image list -> recomputing.")

    print(f"\nExtracting features from {len(df)} images "
          f"({TOTAL_DIM} values each)...")
    start = time.time()
    results = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(extract_features)(p) for p in df["path"]
    )
    print(f"Feature extraction took {time.time() - start:.1f}s")

    ok = np.array([r is not None for r in results])
    if not ok.all():
        print(f"Dropping {(~ok).sum()} images that failed during extraction.")
    df = df[ok].reset_index(drop=True)
    X = np.vstack([r for r in results if r is not None])
    y = df["label"].to_numpy()

    np.savez_compressed(cache_file, X=X, y=y, paths=df["path"].to_numpy(dtype=object))
    return df, X, y


# =============================================================================
# 6. MODEL: BLOCK WEIGHTING + PIPELINE
# =============================================================================
class BlockWeight(BaseEstimator, TransformerMixin):
    """
    Gives a feature block a controlled influence on the SVM.

    The SVM compares images through distances. After standardization every
    column has variance 1, so a block's influence is proportional to its total
    variance (roughly its number of columns). Without correction, HOG (1764
    columns) would drown color (24) and LBP (160).

    fit()      : measure the block's TOTAL variance on the training data.
    transform(): multiply by weight / sqrt(total variance), so every block ends
                 up with total variance = weight**2 (1.0 by default).

    Using the measured variance (not the column count) matters after PCA,
    because the kept components carry only ~95% of the original variance.
    """

    def __init__(self, weight: float = 1.0):
        self.weight = weight

    def fit(self, X, y=None):
        X = np.asarray(X)
        self.total_variance_ = max(float(X.var(axis=0).sum()), 1e-12)
        return self

    def transform(self, X):
        return np.asarray(X) * (self.weight / np.sqrt(self.total_variance_))


def build_pipeline(blocks=("color", "hog", "lbp"), use_pca=True,
                   hog_components=100, hog_weight=1.0, C=1.0, gamma="scale"):
    """
    Pipeline layout (everything is fitted on training data only):

        ColumnTransformer "blocks"
            color : StandardScaler -> BlockWeight
            hog   : StandardScaler -> PCA -> BlockWeight      (dimensionality reduction)
            lbp   : StandardScaler -> BlockWeight
        -> SVC (RBF kernel, class_weight='balanced')

    Why each piece:
      StandardScaler : SVMs and PCA are sensitive to feature scale (PCA finds
                       directions of maximum VARIANCE, which depends on units).
      PCA            : removes noise/redundancy among the strongly correlated
                       neighbouring HOG values and speeds up the SVM.
      BlockWeight    : balances the influence of the three feature types.
      SVC RBF        : non-linear boundary via the kernel trick.
      class_weight   : the classes are imbalanced (~56% organic / 44% recyclable).

    `blocks` and `use_pca` let the ablation study switch parts on and off.
    """
    transformers = []
    for name in blocks:
        steps = [("scale", StandardScaler())]
        if name == "hog" and use_pca:
            steps.append(("pca", PCA(n_components=hog_components,
                                     svd_solver="randomized",
                                     random_state=RANDOM_STATE)))
        weight = hog_weight if name == "hog" else 1.0
        steps.append(("weight", BlockWeight(weight=weight)))

        sl = BLOCK_SLICES[name]
        transformers.append((name, Pipeline(steps), np.arange(sl.start, sl.stop)))

    return Pipeline([
        ("blocks", ColumnTransformer(transformers, remainder="drop")),
        ("svm", SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced",
                    cache_size=1000, random_state=RANDOM_STATE)),
    ])


# =============================================================================
# 7. HYPERPARAMETER TUNING (grid search + 5-fold cross-validation)
# =============================================================================
def tune_hyperparameters(X_train, y_train):
    """
    Search PCA size, HOG weight, C and gamma with stratified 5-fold CV.

    C     : penalty for margin violations. Large C -> narrow margin, low bias,
            high variance (overfitting risk). Small C -> wide margin, high bias.
    gamma : RBF kernel width. Large gamma -> wiggly, overfit boundary.
    scoring='f1_macro' averages F1 over both classes, which is fairer than
    accuracy when classes are imbalanced.

    refit=False because the search runs on a subsample; the final model is
    trained afterwards on the full training set.
    """
    if len(X_train) > SEARCH_SUBSAMPLE:
        X_sub, _, y_sub, _ = train_test_split(
            X_train, y_train, train_size=SEARCH_SUBSAMPLE,
            random_state=RANDOM_STATE, stratify=y_train,
        )
    else:
        X_sub, y_sub = X_train, y_train

    n_combos = int(np.prod([len(v) for v in PARAM_GRID.values()]))
    print(f"\nGrid search: {n_combos} combinations x {CV_FOLDS} folds "
          f"on {len(X_sub)} training images...")

    search = GridSearchCV(
        build_pipeline(),
        PARAM_GRID,
        scoring="f1_macro",
        cv=StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=N_JOBS,
        refit=False,
        verbose=1,
    )
    start = time.time()
    search.fit(X_sub, y_sub)
    print(f"Grid search took {time.time() - start:.1f}s")

    results = pd.DataFrame(search.cv_results_)
    best = results.loc[results["rank_test_score"].idxmin()]
    best_params = best["params"]
    print(f"Best CV macro-F1: {best['mean_test_score']:.4f}")
    print(f"Best parameters : {best_params}")
    results.to_csv(OUTPUT_DIR / "cv_results.csv", index=False)
    return best_params, results


# =============================================================================
# 8. EVALUATION
# =============================================================================
def evaluate(model, X, y, name: str) -> dict:
    """
    Metrics for one dataset. Positive class = recyclable (label 1).

    decision_function gives the signed distance to the SVM hyperplane: > 0 means
    class 1. These scores feed ROC/AUC (ranking quality over all thresholds);
    thresholding at 0 gives the predicted labels (identical to model.predict).
    """
    start = time.time()
    scores = model.decision_function(X)
    predict_time = time.time() - start
    y_pred = (scores > 0).astype(int)

    metrics = {
        "dataset": name,
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "f1_macro": f1_score(y, y_pred, average="macro"),
        "roc_auc": roc_auc_score(y, scores),
        "predict_time_s": predict_time,
    }
    return metrics, scores, y_pred


def run_ablation(X_train, y_train, X_val, y_val, best_params):
    """
    Which feature types and which reduction choices matter? Every configuration
    uses the same SVM settings (the best C/gamma found) and is scored on the
    VALIDATION set, so the test set stays untouched.
    """
    if ABLATION_TRAIN_SIZE and len(X_train) > ABLATION_TRAIN_SIZE:
        X_tr, _, y_tr, _ = train_test_split(
            X_train, y_train, train_size=ABLATION_TRAIN_SIZE,
            random_state=RANDOM_STATE, stratify=y_train,
        )
    else:
        X_tr, y_tr = X_train, y_train

    common = dict(
        hog_components=best_params["blocks__hog__pca__n_components"],
        hog_weight=best_params["blocks__hog__weight__weight"],
        C=best_params["svm__C"],
        gamma=best_params["svm__gamma"],
    )
    configs = [
        ("Color only", ("color",), True),
        ("HOG only (PCA)", ("hog",), True),
        ("LBP only", ("lbp",), True),
        ("Color + HOG (PCA)", ("color", "hog"), True),
        ("All three, HOG with PCA", ("color", "hog", "lbp"), True),
        ("All three, NO PCA", ("color", "hog", "lbp"), False),
    ]

    rows = []
    print(f"\nAblation on {len(X_tr)} training images, scored on validation:")
    for label, blocks, use_pca in configs:
        model = build_pipeline(blocks=blocks, use_pca=use_pca, **common)
        t0 = time.time()
        model.fit(X_tr, y_tr)
        fit_time = time.time() - t0

        metrics, _, _ = evaluate(model, X_val, y_val, "validation")
        n_feat = model.named_steps["blocks"].transform(X_val[:5]).shape[1]
        rows.append({
            "setup": label, "n_features": n_feat,
            "val_f1_macro": metrics["f1_macro"], "val_roc_auc": metrics["roc_auc"],
            "fit_time_s": fit_time, "predict_time_s": metrics["predict_time_s"],
        })
        print(f"  {label:<26} features={n_feat:<5} "
              f"F1={metrics['f1_macro']:.4f} AUC={metrics['roc_auc']:.4f} "
              f"fit={fit_time:.1f}s")

    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DIR / "ablation.csv", index=False)
    return table


# =============================================================================
# 9. PLOTS
# =============================================================================
def _finish_plot(filename: str):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def plot_explained_variance(X_train):
    """
    Cumulative explained variance of the HOG block: how many principal
    components are needed to keep e.g. 95% of the information? The eigenvalue of
    each component is the variance along its direction, and the ratio
    lambda_i / sum(lambda) is its share of the total.
    """
    sl = BLOCK_SLICES["hog"]
    hog_scaled = StandardScaler().fit_transform(X_train[:, sl])
    n_comp = min(400, hog_scaled.shape[1] - 1, hog_scaled.shape[0] - 1)
    pca = PCA(n_components=n_comp, svd_solver="randomized",
              random_state=RANDOM_STATE).fit(hog_scaled)
    cumulative = np.cumsum(pca.explained_variance_ratio_)

    plt.figure(figsize=(7, 4))
    plt.plot(np.arange(1, n_comp + 1), cumulative)
    if cumulative[-1] >= 0.95:
        k95 = int(np.searchsorted(cumulative, 0.95)) + 1
        plt.axhline(0.95, color="red", linestyle="--")
        plt.axvline(k95, color="red", linestyle="--",
                    label=f"95% variance at {k95} components")
        print(f"\nHOG: {k95} components keep 95% of the variance "
              f"(out of {HOG_DIM} columns).")
    plt.xlabel("Number of principal components")
    plt.ylabel("Cumulative explained variance")
    plt.title("PCA on the HOG block")
    plt.legend()
    plt.grid(alpha=0.3)
    _finish_plot("pca_explained_variance.png")


def plot_cv_vs_components(cv_results: pd.DataFrame):
    """Best cross-validated F1 for each tested PCA size."""
    col = "param_blocks__hog__pca__n_components"
    best_per_k = cv_results.groupby(col)["mean_test_score"].max()
    plt.figure(figsize=(6, 4))
    plt.plot(best_per_k.index.astype(int), best_per_k.values, marker="o")
    plt.xlabel("PCA components kept for HOG")
    plt.ylabel("Best CV macro-F1")
    plt.title("Effect of PCA size on classification quality")
    plt.grid(alpha=0.3)
    _finish_plot("cv_score_vs_pca_components.png")


def plot_pca_scatter(model, X_val, y_val):
    """
    2-D PCA view of the final feature space, coloured by class. Overlapping
    clouds mean the classes are hard to separate with these features.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_val), size=min(3000, len(X_val)), replace=False)
    Z = model.named_steps["blocks"].transform(X_val[idx])
    Z2 = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(Z)

    plt.figure(figsize=(6, 5))
    for label, name in enumerate(CLASS_NAMES):
        mask = y_val[idx] == label
        plt.scatter(Z2[mask, 0], Z2[mask, 1], s=6, alpha=0.5, label=name)
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.title("Validation images in the reduced feature space")
    plt.legend()
    _finish_plot("pca_2d_scatter.png")


def plot_test_results(y_test, scores, y_pred):
    """Confusion matrix and ROC curve of the final model on the test set."""
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=CLASS_NAMES, cmap="Blues"
    )
    plt.title("Confusion matrix (test)")
    _finish_plot("confusion_matrix_test.png")

    RocCurveDisplay.from_predictions(y_test, scores, name="SVM")
    plt.plot([0, 1], [0, 1], "k--", label="random guess")
    plt.title("ROC curve (test)")
    plt.legend()
    _finish_plot("roc_curve_test.png")


def plot_misclassified(paths, y_true, y_pred, n=12):
    """Show some test images the model got wrong, for error analysis."""
    wrong = np.where(y_true != y_pred)[0][:n]
    if len(wrong) == 0:
        return
    cols = 4
    rows = int(np.ceil(len(wrong) / cols))
    plt.figure(figsize=(3 * cols, 3 * rows))
    for k, i in enumerate(wrong, start=1):
        plt.subplot(rows, cols, k)
        with Image.open(paths[i]) as img:
            plt.imshow(img.convert("RGB"))
        plt.title(f"true: {CLASS_NAMES[y_true[i]]}\npred: {CLASS_NAMES[y_pred[i]]}",
                  fontsize=9)
        plt.axis("off")
    _finish_plot("misclassified_examples.png")


# =============================================================================
# 10. MAIN
# =============================================================================
def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # --- STEP 1: data ------------------------------------------------------
    print("=" * 70 + "\nSTEP 1: download, list and audit the data\n" + "=" * 70)
    root = download_dataset()
    df = collect_images(root)
    df = audit_and_clean(df)

    # --- STEP 2: features --------------------------------------------------
    print("=" * 70 + "\nSTEP 2: feature extraction\n" + "=" * 70)
    print(f"Feature vector = color {COLOR_DIM} + HOG {HOG_DIM} + LBP {LBP_DIM} "
          f"= {TOTAL_DIM} values per image")
    df, X, y = build_feature_matrix(df)

    # --- STEP 3: split -----------------------------------------------------
    print("=" * 70 + "\nSTEP 3: train / validation / test split\n" + "=" * 70)
    train_idx, val_idx, test_idx = make_splits(df)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    test_paths = df["path"].to_numpy()[test_idx]

    # --- STEP 4: look at the PCA variance curve ------------------------------
    print("=" * 70 + "\nSTEP 4: how much can HOG be reduced?\n" + "=" * 70)
    plot_explained_variance(X_train)

    # --- STEP 5: tune ------------------------------------------------------
    print("=" * 70 + "\nSTEP 5: hyperparameter tuning (cross-validation)\n" + "=" * 70)
    best_params, cv_results = tune_hyperparameters(X_train, y_train)
    plot_cv_vs_components(cv_results)

    # --- STEP 6: ablation --------------------------------------------------
    if RUN_ABLATION:
        print("=" * 70 + "\nSTEP 6: ablation study (validation set)\n" + "=" * 70)
        ablation = run_ablation(X_train, y_train, X_val, y_val, best_params)
        print("\n" + ablation.to_string(index=False))

    # --- STEP 7: final model on ALL training data --------------------------
    print("=" * 70 + "\nSTEP 7: train the final model\n" + "=" * 70)
    final_model = build_pipeline()
    final_model.set_params(**best_params)
    t0 = time.time()
    final_model.fit(X_train, y_train)
    fit_time = time.time() - t0
    print(f"Training time: {fit_time:.1f}s")

    svm = final_model.named_steps["svm"]
    n_sv = int(svm.n_support_.sum())
    print(f"Support vectors: {n_sv} / {len(X_train)} "
          f"({100 * n_sv / len(X_train):.1f}% of the training set)")
    print("A high percentage means the classes overlap a lot in feature space.")
    plot_pca_scatter(final_model, X_val, y_val)

    # --- STEP 8: evaluate --------------------------------------------------
    print("=" * 70 + "\nSTEP 8: evaluation\n" + "=" * 70)
    val_metrics, _, _ = evaluate(final_model, X_val, y_val, "validation")
    test_metrics, test_scores, test_pred = evaluate(final_model, X_test, y_test, "test")

    for m in (val_metrics, test_metrics):
        print(f"\n[{m['dataset'].upper()}] accuracy={m['accuracy']:.4f}  "
              f"precision={m['precision']:.4f}  recall={m['recall']:.4f}  "
              f"F1={m['f1']:.4f}  macro-F1={m['f1_macro']:.4f}  "
              f"AUC={m['roc_auc']:.4f}  predict_time={m['predict_time_s']:.2f}s")

    print("\nClassification report (test):")
    print(classification_report(y_test, test_pred, target_names=CLASS_NAMES, digits=4))
    print("Confusion matrix (test) [rows = true, cols = predicted]:")
    print(confusion_matrix(y_test, test_pred))

    plot_test_results(y_test, test_scores, test_pred)
    plot_misclassified(test_paths, y_test, test_pred)

    # --- STEP 9: save ------------------------------------------------------
    joblib.dump(final_model, OUTPUT_DIR / "svm_model.joblib")
    summary = {
        "best_params": {k: (v if isinstance(v, str) else float(v))
                        for k, v in best_params.items()},
        "n_train": int(len(X_train)),
        "n_support_vectors": n_sv,
        "train_time_s": fit_time,
        "validation": val_metrics,
        "test": test_metrics,
    }
    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAll outputs saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
