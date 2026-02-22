import os
import yaml
import torch
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

def train_model():
    """Train a custom YOLOv8 model on the gun detection dataset."""
    print("Starting gun detection model training...")
    
    # Check for GPU availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Dataset paths
    dataset_dir = Path("gun_detection_clean")
    
    # Check for both possible YAML filenames
    dataset_yaml = None
    for yaml_file in ["data.yaml", "dataset.yaml"]:
        if (dataset_dir / yaml_file).exists():
            dataset_yaml = dataset_dir / yaml_file
            break
    
    # Verify dataset exists
    if not dataset_yaml or not dataset_yaml.exists():
        print(f"Error: Dataset YAML file not found in {dataset_dir}")
        print("Please ensure the dataset is properly set up with either data.yaml or dataset.yaml")
        return
    
    # Load dataset config
    with open(dataset_yaml, 'r') as f:
        dataset_cfg = yaml.safe_load(f)
    
    # Verify dataset has data
    train_img_dir = dataset_dir / dataset_cfg['train']
    if not any(train_img_dir.glob('*.*')):
        print(f"Error: No training images found in {train_img_dir}")
        print("Please add your training images and labels to the dataset directory.")
        return
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("runs") / f"train_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Training configuration
    config = {
        'data': str(dataset_yaml.absolute()),
        'epochs': 100,
        'batch': 16,
        'imgsz': 640,
        'device': device,
        'workers': 4 if device == 'cuda' else 2,
        'project': str(output_dir.parent.absolute()),
        'name': output_dir.name,
        'exist_ok': False,
        'patience': 20,  # Early stopping patience
        'save': True,
        'save_period': 10,  # Save checkpoint every 10 epochs
        'optimizer': 'auto',
        'lr0': 0.01,  # Initial learning rate
        'lrf': 0.01,  # Final learning rate (lr0 * lrf)
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3.0,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        'box': 0.05,  # Box loss gain
        'cls': 0.5,   # Class loss gain
        'dfl': 1.5,   # Distribution Focal Loss gain
        'fl_gamma': 0.0,  # Focal loss gamma
        'hsv_h': 0.015,  # Image HSV-Hue augmentation (fraction)
        'hsv_s': 0.7,    # Image HSV-Saturation augmentation (fraction)
        'hsv_v': 0.4,    # Image HSV-Value augmentation (fraction)
        'degrees': 0.0,  # Image rotation (+/- deg)
        'translate': 0.1,  # Image translation (+/- fraction)
        'scale': 0.5,     # Image scale (+/- gain)
        'shear': 0.0,     # Image shear (+/- deg)
        'perspective': 0.0,  # Image perspective (+/- fraction)
        'flipud': 0.0,    # Image flip up-down (probability)
        'fliplr': 0.5,    # Image flip left-right (probability)
        'mosaic': 1.0,    # Image mosaic (probability)
        'mixup': 0.0,     # Image mixup (probability)
        'copy_paste': 0.0,  # Segment copy-paste (probability)
    }
    
    # Save training config
    with open(output_dir / 'train_config.yaml', 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    try:
        # Load a pre-trained YOLOv8 model
        print("Loading YOLOv8 model...")
        model = YOLO('yolov8x.pt')  # Load a large model for better accuracy
        
        # Train the model
        print(f"Starting training for {config['epochs']} epochs...")
        results = model.train(
            data=config['data'],
            epochs=config['epochs'],
            batch=config['batch'],
            imgsz=config['imgsz'],
            device=config['device'],
            workers=config['workers'],
            project=config['project'],
            name=config['name'],
            exist_ok=config['exist_ok'],
            patience=config['patience'],
            save=config['save'],
            save_period=config['save_period'],
            optimizer=config['optimizer'],
            lr0=config['lr0'],
            lrf=config['lrf'],
            momentum=config['momentum'],
            weight_decay=config['weight_decay'],
            warmup_epochs=config['warmup_epochs'],
            warmup_momentum=config['warmup_momentum'],
            warmup_bias_lr=config['warmup_bias_lr'],
            box=config['box'],
            cls=config['cls'],
            dfl=config['dfl'],
            fl_gamma=config['fl_gamma'],
            hsv_h=config['hsv_h'],
            hsv_s=config['hsv_s'],
            hsv_v=config['hsv_v'],
            degrees=config['degrees'],
            translate=config['translate'],
            scale=config['scale'],
            shear=config['shear'],
            perspective=config['perspective'],
            flipud=config['flipud'],
            fliplr=config['fliplr'],
            mosaic=config['mosaic'],
            mixup=config['mixup'],
            copy_paste=config['copy_paste'],
        )
        
        # Save the best model
        best_model_path = output_dir / 'weights' / 'best.pt'
        print(f"\nTraining complete! Best model saved to: {best_model_path}")
        
        # Export the model to ONNX format
        export_path = best_model_path.with_suffix('.onnx')
        model.export(format='onnx', imgsz=config['imgsz'])
        print(f"Model exported to ONNX format: {export_path}")
        
        return str(best_model_path)
        
    except Exception as e:
        print(f"Error during training: {e}")
        return None

if __name__ == "__main__":
    train_model()
