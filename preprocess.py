
"""
Dataset Audit and Exploratory Data Analysis (EDA)
for the Waste Classification Project.

This script:
1. Checks whether images can be opened.
2. Detects exact duplicates using SHA-256.
3. Reports corrupted images.
4. Analyzes image dimensions.
5. Displays class distribution.
6. Displays 5 random sample images from each class.

It does not modify the original images.
"""

from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image
import hashlib
import random
import matplotlib.pyplot as plt


# ============================================================
# 1. DATASET CONFIGURATION
# ============================================================

DATA_DIR = Path(r"C:\Users\USER\PycharmProjects\PythonProject1\waste")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

categories = ["organic", "recyclable"]

CLASS_FOLDERS = {
    "organic": DATA_DIR / "organic" / "organic",
    "recyclable": DATA_DIR / "recyclable" / "recyclable",
}

RESULTS_DIR = Path("results") / "eda"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. HELPER FUNCTION: SHA-256 HASH
# ============================================================

def sha256_file(file_path):
    """Calculate a file hash in chunks."""

    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


# ============================================================
# 3. DATASET AUDIT + COLLECTING IMAGE PATHS AND LABELS
# ============================================================

def main():

    # Check that both class folders exist
    for class_name, folder in CLASS_FOLDERS.items():
        if not folder.exists():
            raise FileNotFoundError(
                f"Could not find the folder for '{class_name}': {folder}"
            )

    image_paths = []
    labels = []
    path_to_class = {}

    # Collect all image paths and their labels
    for class_name, folder in CLASS_FOLDERS.items():

        for path in folder.rglob("*"):

            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                image_paths.append(path)
                labels.append(class_name)
                path_to_class[path] = class_name

    print(f"Dataset folder: {DATA_DIR}")
    print(f"Image files found: {len(image_paths)}")
    print("\nChecking images and calculating exact hashes...")

    hash_to_paths = defaultdict(list)
    corrupted = []
    dimensions = Counter()
    valid_image_paths = []
    valid_labels = []

    # Check images
    for index, path in enumerate(image_paths, start=1):

        try:
            # Check whether the image is readable
            with Image.open(path) as image:
                image.verify()

            # Reopen to read dimensions
            with Image.open(path) as image:
                dimensions[image.size] += 1

            # Calculate exact hash
            digest = sha256_file(path)
            hash_to_paths[digest].append(path)

            # Keep only readable images for EDA
            valid_image_paths.append(path)
            valid_labels.append(path_to_class[path])

        except Exception as error:
            corrupted.append((path, str(error)))

        if index % 500 == 0:
            print(f"Checked {index}/{len(image_paths)} images...")

    # --------------------------------------------------------
    # 3A. CORRUPTED IMAGES
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print(f"CORRUPTED / UNREADABLE FILES: {len(corrupted)}")
    print("=" * 60)

    if corrupted:
        for path, error in corrupted:
            print(f"- {path}")
            print(f"  Reason: {error}")
    else:
        print("No corrupted or unreadable images found.")

    # --------------------------------------------------------
    # 3B. EXACT DUPLICATES
    # --------------------------------------------------------

    duplicate_groups = [
        sorted(paths, key=lambda p: str(p).lower())
        for paths in hash_to_paths.values()
        if len(paths) > 1
    ]

    print("\n" + "=" * 60)
    print(f"EXACT DUPLICATE GROUPS: {len(duplicate_groups)}")
    print("=" * 60)

    duplicate_copies = 0

    if duplicate_groups:

        for group_number, paths in enumerate(duplicate_groups, start=1):

            duplicate_copies += len(paths) - 1

            print(f"\nGroup {group_number} ({len(paths)} identical files):")

            for path in paths:
                print(f"  - [{path_to_class[path]}] {path}")

            # Check if identical files have different labels
            classes = {path_to_class[path] for path in paths}

            if len(classes) > 1:
                print("  WARNING: Identical files have different class labels.")
                print("  Review these labels manually.")

    else:
        print("No exact duplicate files found.")

    # --------------------------------------------------------
    # 3C. IMAGE DIMENSIONS
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("IMAGE DIMENSIONS (width, height)")
    print("=" * 60)

    if dimensions:
        for size, count in dimensions.most_common():
            print(f"{size}: {count} image(s)")
    else:
        print("No readable images to report dimensions for.")

    # --------------------------------------------------------
    # 3D. AUDIT SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("DATASET AUDIT SUMMARY")
    print("=" * 60)

    print(f"Image files found: {len(image_paths)}")
    print(f"Readable images: {len(valid_image_paths)}")
    print(f"Unreadable/corrupted files: {len(corrupted)}")
    print(f"Exact duplicate groups: {len(duplicate_groups)}")
    print(f"Extra duplicate copies: {duplicate_copies}")

    print("\nOriginal images were not modified.")

    # Run EDA using readable images only
    run_eda(valid_image_paths, valid_labels)


# ============================================================
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

def run_eda(image_paths, labels):

    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # --------------------------------------------------------
    # 4A. CLASS DISTRIBUTION
    # --------------------------------------------------------

    counts = Counter(labels)

    print("\nImages per class:")

    for category in categories:
        print(f"{category}: {counts[category]}")

    plt.figure(figsize=(5, 4))

    class_counts = [counts[category] for category in categories]

    bars = plt.bar(
        categories,
        class_counts,
        color=["#2a9d8f", "#e76f51"]
    )

    for bar in bars:
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(int(bar.get_height())),
            ha="center",
            va="bottom"
        )

    plt.title("Number of Images per Class")
    plt.ylabel("Number of Images")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "eda_class_distribution.png",
        dpi=200
    )

    plt.show()

    # --------------------------------------------------------
    # 4B. RANDOM SAMPLE IMAGES
    # --------------------------------------------------------

    random.seed(42)

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))

    for row, category in enumerate(categories):

        paths = [
            path
            for path, label in zip(image_paths, labels)
            if label == category
        ]

        sample_size = min(5, len(paths))
        selected_paths = random.sample(paths, sample_size)

        for col in range(5):

            axes[row, col].axis("off")

            if col < sample_size:

                with Image.open(selected_paths[col]) as image:
                    axes[row, col].imshow(image.convert("RGB"))

                axes[row, col].set_title(category, fontsize=9)

    plt.suptitle("Random Sample Images from Each Class")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "eda_sample_images.png",
        dpi=200
    )

    plt.show()

    print("\nEDA completed successfully.")
    print(f"EDA graphs saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
