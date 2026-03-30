import os
import cv2
import random
from collections import defaultdict

# Paths
DATA_DIR = "data/unclean"
CLASSES = ["dark", "light", "mid-dark", "mid-light"]

# Hash function for duplicate removal
def dhash(image, hash_size=8):
    resized = cv2.resize(image, (hash_size + 1, hash_size))
    diff = resized[:, 1:] > resized[:, :-1]
    return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])

# Check blur
def is_blurry(image, threshold=100.0):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    fm = cv2.Laplacian(gray, cv2.CV_64F).var()
    return fm < threshold

# Count images
def count_images():
    counts = {}
    for cls in CLASSES:
        folder = os.path.join(DATA_DIR, cls)
        if os.path.exists(folder):
            counts[cls] = len([f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        else:
            counts[cls] = 0
    return counts

# Clean dataset
def clean_dataset():
    print("🔎 Counting images before cleaning:", count_images())
    total_removed = defaultdict(int)

    for cls in CLASSES:
        folder = os.path.join(DATA_DIR, cls)
        if not os.path.exists(folder):
            continue

        seen_hashes = set()
        for file in os.listdir(folder):
            file_path = os.path.join(folder, file)
            if not file.lower().endswith((".jpg", ".jpeg", ".png")):
                os.remove(file_path)
                total_removed["non_image"] += 1
                continue

            img = cv2.imread(file_path)
            if img is None:
                os.remove(file_path)
                total_removed["corrupted"] += 1
                continue

            # Remove duplicates
            h = dhash(img)
            if h in seen_hashes:
                os.remove(file_path)
                total_removed["duplicates"] += 1
                continue
            seen_hashes.add(h)

            # Remove blurry
            if is_blurry(img):
                os.remove(file_path)
                total_removed["blurry"] += 1
                continue

    print("✅ Cleaning complete. Removed:", dict(total_removed))
    print("Counts after cleaning:", count_images())

# Balance classes by smallest class
def balance_classes():
    counts = count_images()
    target = min(counts.values())
    print(f"⚖ Balancing all classes to size: {target}")

    for cls in CLASSES:
        folder = os.path.join(DATA_DIR, cls)
        images = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if len(images) > target:
            to_remove = random.sample(images, len(images) - target)
            for file in to_remove:
                os.remove(os.path.join(folder, file))
            print(f"{cls}: reduced to {target}")
        else:
            print(f"{cls}: already {len(images)} images, no change")
    print("Counts after balancing:", count_images())

if __name__ == "__main__":
    clean_dataset()
    balance_classes()
