# 🔍 Advanced Gun Detection System

### Real-Time Object Detection Using YOLOv8

An advanced computer-vision project that uses **YOLOv8** to detect firearm-like objects in images, videos, and real-time webcam streams.

The system provides an end-to-end pipeline covering **dataset preparation, model training, validation, evaluation, and real-time inference**.

> **Built to explore how modern computer vision can be applied to real-time object detection and safety-oriented monitoring systems.**

---

## ✨ Features

* 🎯 Custom YOLOv8 model training
* 📸 Image-based detection
* 🎥 Video file detection
* 📹 Real-time webcam inference
* 🧹 Dataset preprocessing
* 🔄 Data augmentation
* 📊 Model validation and evaluation
* ⚙️ Configurable confidence threshold
* ⚡ GPU acceleration with CUDA
* 🧪 Dedicated testing and evaluation utilities

---

## 🧠 How It Works

The system follows a complete computer-vision pipeline:

```text
                 ┌──────────────────┐
                 │     Dataset      │
                 └────────┬─────────┘
                          │
                          ▼
                 ┌──────────────────┐
                 │ Preprocessing &  │
                 │   Augmentation   │
                 └────────┬─────────┘
                          │
                          ▼
                 ┌──────────────────┐
                 │   YOLOv8 Model   │
                 │     Training     │
                 └────────┬─────────┘
                          │
                          ▼
                 ┌──────────────────┐
                 │ Model Validation │
                 │  & Evaluation    │
                 └────────┬─────────┘
                          │
                          ▼
              ┌───────────┴───────────┐
              │                       │
              ▼                       ▼
       ┌─────────────┐        ┌──────────────┐
       │ Image/Video │        │    Webcam    │
       │  Detection  │        │  Detection   │
       └─────────────┘        └──────────────┘
```

---

## 🛠️ Technology Stack

| Technology  | Purpose                   |
| ----------- | ------------------------- |
| Python      | Core programming language |
| YOLOv8      | Object detection          |
| Ultralytics | YOLO framework            |
| OpenCV      | Image/video processing    |
| CUDA        | GPU acceleration          |
| NumPy       | Numerical operations      |

---

## 📋 Prerequisites

Before running the project, make sure you have:

* Python **3.8+**
* NVIDIA GPU with CUDA support *(recommended for training)*
* Minimum **16 GB RAM**
* Webcam *(for real-time detection)*
* Sufficient storage for datasets and trained models

CPU inference is possible, but GPU hardware is recommended for training and faster inference.

---

# ⚙️ Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd Hackathon-Gun-Detection
```

### 2. Create a virtual environment

#### Windows

```bash
python -m venv venv
```

```bash
.\venv\Scripts\activate
```

#### Linux / macOS

```bash
python3 -m venv venv
```

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

# 📂 Dataset Preparation

The project uses the YOLO dataset format.

Run:

```bash
python setup_dataset.py
```

Recommended structure:

```text
gun_detection_clean/
│
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
│
└── dataset.yaml
```

Each image should have a corresponding YOLO-format annotation.

---

# 🧠 Model Training

Train the custom YOLOv8 model using:

```bash
python train_improved.py
```

Training outputs are stored in:

```text
runs/train/
```

The best-performing model is typically available at:

```text
runs/train/weights/best.pt
```

---

# 🧪 Model Testing

## Test an Image

```bash
python test_model.py --model runs/train/weights/best.pt --image path/to/image.jpg
```

## Test Using Webcam

```bash
python test_model.py --model runs/train/weights/best.pt --webcam
```

---

# 🎥 Real-Time Detection

Run the real-time detector:

```bash
python improved_gun_detector.py
```

The application processes frames from the selected input source and applies the trained YOLOv8 model.

Press:

```text
q
```

to exit the application.

---

# 📊 Model Evaluation

Evaluate the trained model using:

```bash
python evaluate_model.py --model runs/train/weights/best.pt --data gun_detection_clean/dataset.yaml
```

Evaluation can be used to analyze the model's detection performance on unseen test data.

---

# ⚙️ Configuration

The detection system supports configurable parameters such as:

| Parameter  | Description                    | Default      |
| ---------- | ------------------------------ | ------------ |
| `--source` | Image, video, or camera source | `0`          |
| `--model`  | YOLO model path                | `yolov8n.pt` |
| `--conf`   | Detection confidence threshold | `0.7`        |
| `--iou`    | IoU threshold for NMS          | `0.45`       |

Example:

```bash
python test_model.py --model runs/train/weights/best.pt --conf 0.7 --iou 0.45
```

---

# 📁 Project Structure

```text
Hackathon-Gun-Detection/
│
├── gun_detection.py
├── improved_gun_detector.py
├── train_improved.py
├── test_model.py
├── evaluate_model.py
├── setup_dataset.py
│
├── requirements.txt
├── README.md
│
├── gun_detection_clean/
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   │
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
│
└── runs/
    └── train/
        └── weights/
            └── best.pt
```

---

# 📈 Detection Pipeline

```text
Camera / Image / Video
          ↓
     Frame Capture
          ↓
   Image Preprocessing
          ↓
      YOLOv8 Model
          ↓
   Object Detection
          ↓
 Confidence Filtering
          ↓
 Non-Max Suppression
          ↓
 Detection Results
```

---

# ⚡ Performance

Performance depends on:

* GPU/CPU hardware
* YOLOv8 model variant
* Input resolution
* Confidence threshold
* Dataset quality
* Number of objects per frame

For real-time applications, GPU acceleration is recommended.

---

# 🔬 Project Goals

This project demonstrates practical implementation of:

* Computer vision
* Object detection
* Deep learning
* Transfer learning
* Dataset preparation
* Model evaluation
* Real-time video processing

It can serve as a foundation for studying **real-time visual recognition systems**.

---

# 🔐 Responsible Use

This project is intended for **educational, research, and controlled computer-vision experimentation**.

Detection models can produce false positives and false negatives. Results should not be treated as definitive evidence of a weapon or used as the sole basis for high-stakes decisions.

Any deployment involving real-world monitoring should consider privacy, applicable laws, human verification, and appropriate safety procedures.

---

# 🔮 Future Improvements

Potential improvements include:

* 📱 Mobile/edge deployment
* ⚡ Model optimization for faster inference
* 🎯 Improved dataset diversity
* 📊 Advanced performance analytics
* 🌐 Web-based monitoring dashboard
* 🔔 Configurable alerts
* 🧠 Model comparison across YOLO versions
* 📹 Multi-camera support
* ☁️ Cloud-based inference
* 📈 Real-time detection statistics

---

# 👨‍💻 Author

### Vinay

Computer Science & Engineering Student

Interested in:

* 🤖 Artificial Intelligence
* 👁️ Computer Vision
* 💻 Software Development
* 📊 Data Analytics
* 🚀 Innovative Technology

GitHub:

https://github.com/Vinay-9AI

---

## ⭐ Project

If you find this project useful for learning computer vision and object detection, consider giving the repository a ⭐.

---

## 📜 License

This project is intended for educational and research purposes. Please review applicable licenses for the datasets, models, and third-party libraries used with the project.
