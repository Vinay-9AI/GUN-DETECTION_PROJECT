# Advanced Gun Detection System

A comprehensive gun detection system using YOLOv8, featuring model training, validation, and real-time detection capabilities.

## Features

- Custom YOLOv8 model training for gun detection
- Real-time detection with high accuracy
- Data preprocessing and augmentation
- Model evaluation and testing utilities
- Webcam and video file support

## Prerequisites

- Python 3.8 or higher
- NVIDIA GPU with CUDA support (highly recommended for training)
- Webcam (for real-time detection)
- At least 16GB RAM (32GB recommended for training)

## Installation

1. Clone this repository:
   ```bash
   git clone <repository-url>
   cd Hackathon-Gun-Detection
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate  # Windows
   source venv/bin/activate  # Linux/Mac
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Dataset Preparation

1. Set up the dataset structure:
   ```bash
   python setup_dataset.py
   ```

2. Organize your dataset:
   ```
   gun_detection_clean/
   ├── images/
   │   ├── train/     # Training images
   │   ├── val/       # Validation images
   │   └── test/      # Test images
   └── labels/
       ├── train/     # Training labels (YOLO format)
       ├── val/       # Validation labels
       └── test/      # Test labels
   ```

## Training

1. Start training the model:
   ```bash
   python train_improved.py
   ```

2. Monitor training progress in the `runs/train` directory.

## Testing

### Test on an image:
```bash
python test_model.py --model runs/train/weights/best.pt --image path/to/image.jpg
```

### Test with webcam:
```bash
python test_model.py --model runs/train/weights/best.pt --webcam
```

## Real-time Detection

For real-time detection using the trained model:
```bash
python improved_gun_detector.py
```

## Model Evaluation

To evaluate the trained model on the test set:
```bash
python evaluate_model.py --model runs/train/weights/best.pt --data gun_detection_clean/dataset.yaml
```

### Options

- `--source`: Video file path or camera index (default: 0 for webcam)
- `--model`: Path to custom YOLO model (default: yolov8n.pt)
- `--conf`: Confidence threshold (default: 0.7)
- `--iou`: IOU threshold for NMS (default: 0.45)

## Controls

- Press 'q' to quit the application

## Project Structure

- `gun_detection.py`: Main application script
- `requirements.txt`: Required Python packages
- `README.md`: This file

## Notes

- The default model (yolov8n.pt) is automatically downloaded on first run
- For better accuracy, consider training a custom model on gun detection datasets
- Performance may vary based on your hardware configuration
