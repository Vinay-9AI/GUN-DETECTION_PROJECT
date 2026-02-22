import os
import zipfile
import requests
from tqdm import tqdm

def download_file(url, filename):
    """Download a file with progress bar"""
    print(f"Downloading {filename}...")
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(filename, 'wb') as f, tqdm(
        desc=filename,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(chunk_size=1024):
            size = f.write(data)
            bar.update(size)

def organize_dataset():
    """Organize the dataset into proper YOLO format"""
    # Create necessary directories
    os.makedirs('gun_detection_dataset/images/train', exist_ok=True)
    os.makedirs('gun_detection_dataset/images/val', exist_ok=True)
    os.makedirs('gun_detection_dataset/labels/train', exist_ok=True)
    os.makedirs('gun_detection_dataset/labels/val', exist_ok=True)
    
    # Create sample dataset (you should replace this with real data)
    print("Creating sample dataset structure...")
    
    # Create dataset configuration
    data_config = {
        'path': os.path.abspath('gun_detection_dataset'),
        'train': 'images/train',
        'val': 'images/val',
        'names': {0: 'gun'},
        'download': 'https://example.com/gun_dataset.zip'  # Replace with actual dataset
    }
    
    # Save the configuration
    with open('gun_detection_dataset/dataset.yaml', 'w') as f:
        yaml.dump(data_config, f)
    
    print("Dataset structure created. Please add your training images and labels.")
    print(f"Training images: gun_detection_dataset/images/train/")
    print(f"Training labels: gun_detection_dataset/labels/train/")
    print(f"Validation images: gun_detection_dataset/images/val/")
    print(f"Validation labels: gun_detection_dataset/labels/val/")

def main():
    # Create dataset directory
    os.makedirs('gun_detection_dataset', exist_ok=True)
    
    # For actual training, you should:
    # 1. Collect gun images (or download from a reliable source)
    # 2. Annotate them with bounding boxes
    # 3. Split into train/val sets
    # 4. Convert to YOLO format
    
    # For now, we'll just create the directory structure
    organize_dataset()
    
    print("\nNext steps:")
    print("1. Add your training images to gun_detection_dataset/images/train/")
    print("2. Add corresponding label files to gun_detection_dataset/labels/train/")
    print("3. Add validation images to gun_detection_dataset/images/val/")
    print("4. Add corresponding label files to gun_detection_dataset/labels/val/")
    print("5. Run train_gun_detector.py")

if __name__ == "__main__":
    main()
