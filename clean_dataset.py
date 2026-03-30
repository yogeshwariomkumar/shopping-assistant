import os
import shutil
from PIL import Image
import imagehash
import cv2
from tqdm import tqdm

# -----------------------------
# Paths
# -----------------------------
RAW_DATASET = "dress_dataset"           # Original dataset
CLEANED_DATASET = "Cleaned_dress_dataset"  # Folder for cleaned dataset

# -----------------------------
# Parameters
# -----------------------------
BLUR_THRESHOLD = 100  # Variance of Laplacian threshold for blur detection

# -----------------------------
# Helper functions
# -----------------------------
def is_blurry(image_path, threshold=BLUR_THRESHOLD):
    img = cv2.imread(image_path)
    if img is None:
        return True
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold

def remove_duplicates_and_blur(class_path):
    seen_hashes = set()
    valid_images = []

    for filename in os.listdir(class_path):
        file_path = os.path.join(class_path, filename)
        if not os.path.isfile(file_path):
            continue

        # Skip blurry images
        if is_blurry(file_path):
            continue

        # Skip duplicates
        try:
            img = Image.open(file_path)
            img_hash = imagehash.average_hash(img)
            if img_hash in seen_hashes:
                continue
            seen_hashes.add(img_hash)
            valid_images.append(filename)
        except Exception as e:
            print(f"⚠️ Skipping {file_path}: {e}")

    return valid_images

# -----------------------------
# Main cleaning function
# -----------------------------
def clean_and_balance_dataset():
    print("🧹 Starting dataset cleaning...")

    # Remove old cleaned folder
    if os.path.exists(CLEANED_DATASET):
        shutil.rmtree(CLEANED_DATASET)
    os.makedirs(CLEANED_DATASET, exist_ok=True)

    # Collect valid images for all classes
    cleaned_data = {}
    for root, dirs, _ in os.walk(RAW_DATASET):
        for dir_name in dirs:
            class_path = os.path.join(root, dir_name)
            rel_path = os.path.relpath(class_path, RAW_DATASET)
            print(f"\n📂 Cleaning class: {rel_path}")
            valid_images = remove_duplicates_and_blur(class_path)
            cleaned_data[rel_path] = valid_images
            print(f"✅ {len(valid_images)} images kept after removing duplicates/blurry")

    # Filter out empty classes
    non_empty_classes = {k: v for k, v in cleaned_data.items() if len(v) > 0}
    if not non_empty_classes:
        print("⚠️ No images left after cleaning. Exiting.")
        return

    # Balance dataset
    min_size = min(len(files) for files in non_empty_classes.values())
    print(f"\n📊 Smallest class has {min_size} images. Balancing all classes to this size.")

    # Copy cleaned & balanced images to cleaned dataset
    for class_name, files in non_empty_classes.items():
        balanced_files = files[:min_size]
        dst_dir = os.path.join(CLEANED_DATASET, class_name)
        os.makedirs(dst_dir, exist_ok=True)
        for file in balanced_files:
            src_path = os.path.join(RAW_DATASET, class_name, file)
            dst_path = os.path.join(dst_dir, file)
            if os.path.exists(src_path):
                shutil.copy2(src_path, dst_path)

    print("\n🎉 Dataset cleaning completed!")
    print(f"✅ Cleaned dataset saved at: {CLEANED_DATASET}")

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    clean_and_balance_dataset()
