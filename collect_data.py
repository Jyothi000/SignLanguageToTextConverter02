import cv2
import os
import numpy as np
import time

# Create dataset directory structure
dataset_path = "dataset"
labels = ['A','B','C','D','E','F','G','H','I','K','L','M',
          'N','O','P','Q','R','S','T','U','V','W','X','Y']

# Ensure all label directories exist
for label in labels:
    label_path = os.path.join(dataset_path, label)
    os.makedirs(label_path, exist_ok=True)

print("Sign Language Data Collection")
print("=" * 50)
print(f"Labels to collect: {', '.join(labels)}")
print("Press 'c' to capture an image for current letter")
print("Press 'n' to move to next letter")
print("Press 'q' to quit")
print("=" * 50)

# Initialize camera with DirectShow backend (more reliable on Windows)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("DirectShow failed, trying default backend...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera. Please check your webcam.")
        exit()

# Set camera properties for better performance
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

# Warm up camera
time.sleep(2)

current_label_idx = 0
images_per_label = 50  # Number of images to collect per letter
collected_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    
    # Draw ROI box (hand region)
    roi_x1, roi_y1 = 100, 100
    roi_x2, roi_y2 = 300, 300
    cv2.rectangle(frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (255, 0, 0), 2)
    
    # Display current label and count
    current_label = labels[current_label_idx]
    cv2.putText(frame, f"Current: {current_label}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Collected: {collected_count}/{images_per_label}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, "Press 'c' to capture, 'n' for next, 'q' to quit", (10, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    cv2.imshow("Data Collection", frame)
    
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('c'):
        # Extract ROI and save
        roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
        if collected_count < images_per_label:
            filename = f"{dataset_path}/{current_label}/{current_label}_{collected_count}.jpg"
            cv2.imwrite(filename, roi)
            collected_count += 1
            print(f"Captured image {collected_count}/{images_per_label} for {current_label}")
        
        if collected_count >= images_per_label:
            print(f"Completed {current_label}! Press 'n' to move to next letter.")
    
    elif key == ord('n'):
        # Move to next label
        if collected_count > 0:
            print(f"Finished collecting {collected_count} images for {current_label}")
        current_label_idx = (current_label_idx + 1) % len(labels)
        current_label = labels[current_label_idx]
        collected_count = 0
        print(f"Now collecting for: {current_label}")
    
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\nData collection complete!")
print("You can now run train.py to train the model.")
