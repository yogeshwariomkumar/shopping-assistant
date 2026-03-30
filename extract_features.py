import os
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tqdm import tqdm  # optional, for progress bar

# ----- CONFIG -----
dataset_root = r"C:\Users\SAVITHA R\Desktop\Skin_tone_project\Cleaned_dress_dataset"  
features_path = r"C:\Users\SAVITHA R\Desktop\Skin_tone_project\features.npy"
labels_path = r"C:\Users\SAVITHA R\Desktop\Skin_tone_project\labels.npy"

# ----- LOAD MODEL -----
feature_extractor = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")
print("✅ MobileNetV2 loaded!")

# ----- EXTRACT FEATURES -----
features = []
labels = []

for subfolder in os.listdir(dataset_root):
    subfolder_path = os.path.join(dataset_root, subfolder)
    if os.path.isdir(subfolder_path):
        print(f"\n📂 Processing {subfolder}...")
        for fname in tqdm(os.listdir(subfolder_path)):
            if fname.lower().endswith((".jpg", ".png")):
                img_path = os.path.join(subfolder_path, fname)
                try:
                    # Load image
                    img = image.load_img(img_path, target_size=(224, 224))
                    x = image.img_to_array(img)
                    x = np.expand_dims(x, axis=0)
                    x = preprocess_input(x)
                    
                    # Extract features
                    feat = feature_extractor.predict(x, verbose=0)
                    features.append(feat.flatten())
                    labels.append(subfolder)
                except Exception as e:
                    print(f"⚠️ Skipping {fname}: {e}")

features = np.array(features)
labels = np.array(labels)

# ----- SAVE FEATURES -----
np.save(features_path, features)
np.save(labels_path, labels)

print(f"\n✅ Features saved to {features_path} with shape {features.shape}")
print(f"✅ Labels saved to {labels_path} with shape {labels.shape}")
