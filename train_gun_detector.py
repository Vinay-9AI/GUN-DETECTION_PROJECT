import os
import yaml
import torch
from ultralytics import YOLO
from pathlib import Path
import shutil

# Check if CUDA is available
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Create necessary directories
os.makedirs('gun_detection_dataset/images/train', exist_ok=True)
os.makedirs('gun_detection_dataset/images/val', exist_ok=True)
os.makedirs('gun_detection_dataset/labels/train', exist_ok=True)
os.makedirs('gun_detection_dataset/labels/val', exist_ok=True)

# Create dataset configuration
data_config = {
    'path': 'gun_detection_dataset',
    'train': 'images/train',
    'val': 'images/val',
    'names': {0: 'gun'}
}

# Save the configuration
os.makedirs('gun_detection_dataset', exist_ok=True)
with open('gun_detection_dataset/dataset.yaml', 'w') as f:
    yaml.dump(data_config, f)

# Load a pre-trained YOLOv8n model
model = YOLO('yolov8n.pt')

# Training configuration
training_config = {
    'data': 'gun_detection_dataset/dataset.yaml',
    'imgsz': 640,
    'epochs': 100,
    'batch': 16,
    'name': 'gun_detection',
    'device': 0 if device == 'cuda' else 'cpu',
    'patience': 20,  # Early stopping patience
    'lr0': 0.01,     # Initial learning rate
    'lrf': 0.1,      # Final learning rate (lr0 * lrf)
    'momentum': 0.937,
    'weight_decay': 0.0005,
    'warmup_epochs': 3.0,
    'warmup_momentum': 0.8,
    'warmup_bias_lr': 0.1,
    'box': 0.05,     # Box loss gain
    'cls': 0.5,      # Class loss gain
    'dfl': 1.5,      # Distribution Focal Loss gain
    'fl_gamma': 0.0,  # Focal loss gamma (efficientDet default gamma=1.5)
    'hsv_h': 0.015,  # Image HSV-Hue augmentation (fraction)
    'hsv_s': 0.7,    # Image HSV-Saturation augmentation (fraction)
    'hsv_v': 0.4,    # Image HSV-Value augmentation (fraction)
    'degrees': 0.0,  # Image rotation (+/- deg)
    'translate': 0.1,  # Image translation (+/- fraction)
    'scale': 0.5,    # Image scale (+/- gain)
    'shear': 0.0,    # Image shear (+/- deg)
    'perspective': 0.0,  # Image perspective (+/- fraction), range 0-0.001
    'flipud': 0.0,   # Image flip up-down (probability)
    'fliplr': 0.5,   # Image flip left-right (probability)
    'mosaic': 1.0,   # Image mosaic (probability)
    'mixup': 0.0,    # Image mixup (probability)
    'copy_paste': 0.0,  # Segment copy-paste (probability)
    'erasing': 0.4,  # Random erasing (probability)
    'crop_fraction': 1.0,  # Fraction of image to crop (0-1)
}

# Save training config
with open('gun_detection_dataset/training_config.yaml', 'w') as f:
    yaml.dump(training_config, f)

# Train the model
print("Starting training...")
model.train(**training_config)

# Validate the model
metrics = model.val()
print(f"mAP50-95: {metrics.box.map} | mAP50: {metrics.box.map50}")

# Export to ONNX if CUDA is available
if device == 'cuda':
    model.export(format='onnx', dynamic=True, simplify=True)
    print("Model exported to ONNX format")
