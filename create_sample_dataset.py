import os
import shutil
import cv2
import numpy as np
from pathlib import Path

# Create directories
data_dir = Path('gun_detection_dataset')
(train_img_dir, val_img_dir) = (data_dir / 'images' / 'train', data_dir / 'images' / 'val')
(train_label_dir, val_label_dir) = (data_dir / 'labels' / 'train', data_dir / 'labels' / 'val')

for d in [train_img_dir, val_img_dir, train_label_dir, val_label_dir]:
    d.mkdir(parents=True, exist_ok=True)

# Create sample images and labels
def create_sample_image(path, has_gun=True):
    """Create a sample image with or without a gun"""
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    
    if has_gun:
        # Draw a simple gun shape (rectangle)
        cv2.rectangle(img, (300, 300), (500, 340), (255, 255, 255), -1)  # Gun body
        cv2.rectangle(img, (450, 280), (500, 360), (200, 200, 200), -1)  # Gun handle
        
        # Create label file (YOLO format: class x_center y_center width height)
        label = "0 0.625 0.5 0.3125 0.125\n"  # Gun class (0), normalized coordinates
        label_path = str(path).replace('images', 'labels').replace('.jpg', '.txt')
        with open(label_path, 'w') as f:
            f.write(label)
    
    cv2.imwrite(str(path), img)
    
    if not has_gun:
        # Create empty label file for images without guns
        label_path = str(path).replace('images', 'labels').replace('.jpg', '.txt')
        Path(label_path).touch()

# Create sample dataset
print("Creating sample dataset...")
for i in range(10):  # 10 training images
    img_path = train_img_dir / f'train_{i}.jpg'
    create_sample_image(img_path, has_gun=(i % 2 == 0))  # Alternate between gun and no-gun

for i in range(4):  # 4 validation images
    img_path = val_img_dir / f'val_{i}.jpg'
    create_sample_image(img_path, has_gun=(i % 2 == 0))

print(f"Sample dataset created at {data_dir}")
print("Run 'python train_gun_detector.py' to train the model")
