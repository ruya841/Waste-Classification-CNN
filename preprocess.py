"""
Dry-run dataset audit for the waste classification project.

Expected folder structure:
waste/
    organic/
        organic/
            image files...
    recyclable/
        recyclable/
            image files...

This script:
1. Checks whether image files can be opened.
2. Detects exact duplicates using SHA-256 hashes.
3. Prints corrupted files and duplicate candidates.
4. Prints image dimensions for inspection.

It does NOT move, delete, resize, convert, or otherwise modify any images.
Exact duplicate detection is O(n) average hash-table operations, plus file-reading
and hashing time. It detects byte-for-byte identical files, not visually similar
images saved with different compression or dimensions.
"""

from pathlib import Path
from collections import defaultdict, Counter
from PIL import Image
import hashlib

# Dataset location
DATA_DIR = Path(r"C:\Users\USER\PycharmProjects\PythonProject1\waste")

# Accepted image file extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# The inner folders from the directory tree you shared
CLASS_FOLDERS = {
    "organic": DATA_DIR / "organic" / "organic",
    "recyclable": DATA_DIR / "recyclable" / "recyclable",
}


def sha256_file(file_path):
    """Calculate a file hash in chunks so the whole file is not loaded into memory."""
    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        # Read 1 MB at a time to keep memory use low
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    # Check that both expected class folders exist
    for class_name, folder in CLASS_FOLDERS.items():
        if not folder.exists():
            raise FileNotFoundError(
                f"Could not find the folder for '{class_name}': {folder}\n"
                "Please check DATA_DIR and the folder names."
            )

    # Collect image paths and remember each image's class
    image_paths = []
    path_to_class = {}

    for class_name, folder in CLASS_FOLDERS.items():
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                image_paths.append(path)
                path_to_class[path] = class_name

    print(f"Dataset folder: {DATA_DIR}")
    print(f"Image files found: {len(image_paths)}")
    print("\nChecking images and calculating exact hashes...")

    # Store each hash and all paths with that exact file content
    hash_to_paths = defaultdict(list)
    corrupted = []
    dimensions = Counter()

    for index, path in enumerate(image_paths, start=1):
        try:
            # verify() checks whether the image file is structurally readable
            with Image.open(path) as image:
                image.verify()

            # Reopen after verify() to safely read dimensions
            with Image.open(path) as image:
                dimensions[image.size] += 1

            # Files with identical SHA-256 hashes have identical contents
            digest = sha256_file(path)
            hash_to_paths[digest].append(path)

        except Exception as error:
            corrupted.append((path, str(error)))

        if index % 500 == 0:
            print(f"Checked {index}/{len(image_paths)} images...")

    # Print corrupted image details
    print("\n" + "=" * 60)
    print(f"CORRUPTED / UNREADABLE FILES: {len(corrupted)}")
    print("=" * 60)

    if corrupted:
        for path, error in corrupted:
            print(f"- {path}")
            print(f"  Reason: {error}")
    else:
        print("No corrupted or unreadable images found.")

    # Print exact duplicate groups; do not remove or move anything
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

            # Warn if identical file contents appear under different class labels
            classes = {path_to_class[path] for path in paths}
            if len(classes) > 1:
                print("  WARNING: These identical files have different class labels.")
                print("           Review labels manually; nothing was changed.")

    else:
        print("No exact duplicate files found.")

    # Print image dimensions
    print("\n" + "=" * 60)
    print("IMAGE DIMENSIONS (width, height)")
    print("=" * 60)

    if dimensions:
        for size, count in dimensions.most_common():
            print(f"{size}: {count} image(s)")
    else:
        print("No readable images to report dimensions for.")

    # Final summary
    print("\n" + "=" * 60)
    print("SUMMARY — DRY RUN ONLY")
    print("=" * 60)
    print(f"Image files found: {len(image_paths)}")
    print(f"Unreadable/corrupted files: {len(corrupted)}")
    print(f"Exact duplicate groups: {len(duplicate_groups)}")
    print(f"Extra duplicate copies: {duplicate_copies}")
    print("\nNo images were moved, deleted, resized, or modified.")


if __name__ == "__main__":
    main()
