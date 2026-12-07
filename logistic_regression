import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import hog, local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def extract_features(img_path, size=(128, 128)):
    with Image.open(img_path) as raw_img:
        img = raw_img.convert("RGB").resize(size)
        rgb = np.asarray(img, dtype=np.float32) / 255.0

        color_mean = rgb.mean(axis=(0, 1))
        color_std = rgb.std(axis=(0, 1))

        gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0

    hog_feat = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True,
    )

    lbp = local_binary_pattern(
        np.asarray(gray * 255, dtype=np.uint8), P=8, R=1, method="uniform"
    )
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)

    return np.concatenate([color_mean, color_std, hog_feat, lbp_hist])


def build_feature_matrix(paths_list, name="", log_every=2000):
    t_start = time.time()
    features = []
    total = len(paths_list)
    for idx, p in enumerate(paths_list, start=1):
        features.append(extract_features(p))
        if idx % log_every == 0 or idx == total:
            elapsed = time.time() - t_start
            print(f"[{name}] {idx}/{total} images processed ({elapsed:.1f}s)")
    return np.array(features, dtype=np.float32)


def main():
    base_dir = Path(
        os.environ.get(
            "WASTE_DATA_DIR",
            "/kaggle/input/datasets/sujaykapadnis/cnn-waste-classification-image-dataset",
        )
    )
    folders = {
        0: base_dir / "organic" / "organic",
        1: base_dir / "recyclable" / "recyclable",
    }

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths, labels = [], []

    for label, folder in folders.items():
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in exts:
                paths.append(p)
                labels.append(label)

    # Split dataset: 80% train, 10% validation, 10% test (stratified)
    X_train_paths, X_temp_paths, y_train, y_temp = train_test_split(
        paths, labels, test_size=0.20, stratify=labels, random_state=42
    )
    X_val_paths, X_test_paths, y_val, y_test = train_test_split(
        X_temp_paths, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    X_train_feat = build_feature_matrix(X_train_paths, "Train")
    X_val_feat = build_feature_matrix(X_val_paths, "Val")
    X_test_feat = build_feature_matrix(X_test_paths, "Test")

    best_c = None
    best_val_f1 = -1.0

    for c_val in [0.01, 0.1, 1.0, 10.0]:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=0.95, random_state=42)),
                ("clf", LogisticRegression(C=c_val, max_iter=1000, random_state=42)),
            ]
        )
        pipe.fit(X_train_feat, y_train)
        val_preds = pipe.predict(X_val_feat)
        val_f1 = f1_score(y_val, val_preds)
        print(f"C={c_val} -> Val F1: {val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_c = c_val

    final_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, random_state=42)),
            ("clf", LogisticRegression(C=best_c, max_iter=1000, random_state=42)),
        ]
    )

    t_train_start = time.time()
    final_model.fit(X_train_feat, y_train)
    train_time = time.time() - t_train_start

    t_pred_start = time.time()
    y_test_pred = final_model.predict(X_test_feat)
    y_test_prob = final_model.predict_proba(X_test_feat)[:, 1]
    pred_time = time.time() - t_pred_start

    print("\n" + "=" * 50)
    print(f"Best C: {best_c}")
    print(
        f"PCA Components kept (95% variance): {final_model.named_steps['pca'].n_components_}"
    )
    print(f"Training Time (sec): {train_time:.3f}")
    print(f"Inference Time on Test (sec): {pred_time:.4f}")
    print("=" * 50)
    print(f"Test Accuracy : {accuracy_score(y_test, y_test_pred):.4f}")
    print(f"Test Precision: {precision_score(y_test, y_test_pred):.4f}")
    print(f"Test Recall   : {recall_score(y_test, y_test_pred):.4f}")
    print(f"Test F1-score : {f1_score(y_test, y_test_pred):.4f}")
    print(f"Test ROC-AUC  : {roc_auc_score(y_test, y_test_prob):.4f}")
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_test_pred))
    print(
        "\nClassification Report:\n",
        classification_report(
            y_test, y_test_pred, target_names=["organic", "recyclable"]
        ),
    )


if __name__ == "__main__":
    main()
