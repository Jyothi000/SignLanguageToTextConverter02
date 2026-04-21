import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

model = load_model("model/cnn_model.h5")

labels = [
    'A','B','C','D','E','F','G','H','I','K','L','M',
    'N','O','P','Q','R','S','T','U','V','W','X','Y'
]

# Test with first 10 images from dataset/A
test_images = [f"dataset/A/{i}.jpg" for i in range(10)]

print("Testing model predictions on dataset/A images:")
print("=" * 60)

for img_path in test_images:
    if os.path.exists(img_path):
        img = cv2.imread(img_path)
        if img is not None:
            img_resized = cv2.resize(img, (64, 64))
            img_resized = img_resized / 255.0
            img_resized = np.expand_dims(img_resized, axis=0)
            
            pred = model.predict(img_resized, verbose=0)
            confidence = np.max(pred)
            index = np.argmax(pred)
            predicted_label = labels[index]
            
            print(f"Image: {img_path}")
            print(f"Predicted: {predicted_label} (Confidence: {confidence:.4f})")
            print(f"Expected: A")
            print(f"Correct: {predicted_label == 'A'}")
            print("-" * 60)
        else:
            print(f"Failed to load: {img_path}")
    else:
        print(f"File not found: {img_path}")

print("\nTop 3 predictions for first image:")
img = cv2.imread("dataset/A/0.jpg")
if img is not None:
    img_resized = cv2.resize(img, (64, 64))
    img_resized = img_resized / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)
    
    pred = model.predict(img_resized, verbose=0)
    top_3_indices = pred[0].argsort()[-3:][::-1]
    
    for i, idx in enumerate(top_3_indices):
        print(f"{i+1}. {labels[idx]}: {pred[0][idx]:.4f}")
