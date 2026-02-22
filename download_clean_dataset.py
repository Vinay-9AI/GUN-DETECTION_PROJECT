import os
import shutil
import zipfile
import requests
from pathlib import Path
from tqdm import tqdm

def download_file(url: str, filename: str):
    """Download a file with progress bar."""
    print(f"Downloading {filename}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024  # 1 Kibibyte
    
    with open(filename, 'wb') as f, tqdm(
        desc=filename,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(block_size):
            size = f.write(data)
            bar.update(size)

def download_gun_dataset():
    """Download a clean gun detection dataset."""
    # Create dataset directory
    dataset_dir = Path("gun_detection_clean")
    dataset_dir.mkdir(exist_ok=True)
    
    # Download a sample gun detection dataset
    # Note: In a real-world scenario, you would use your own dataset or 
    # a properly licensed dataset from a reliable source
    dataset_url = "https://public.roboflow.com/ds/[YOUR_API_KEY]?key=YOUR_API_KEY"
    
    try:
        # Example dataset URL (replace with actual dataset URL)
        # This is a placeholder - you'll need to get a real dataset URL
        print("Please download a gun detection dataset from:")
        print("1. Roboflow Universe: https://universe.roboflow.com/")
        print("2. Kaggle Gun Detection datasets")
        print("3. Google's Open Images Dataset")
        print("\nAfter downloading, place the dataset in the following structure:")
        print(f"{dataset_dir}/")
        print("├── images/")
        print("│   ├── train/")
        print("│   ├── val/")
        print("│   └── test/")
        print("└── labels/")
        print("    ├── train/")
        print("    ├── val/")
        print("    └── test/")
        
        # Create a sample dataset structure if no dataset is found
        setup_sample_dataset(dataset_dir)
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("Falling back to sample dataset creation...")
        setup_sample_dataset(dataset_dir)

def setup_sample_dataset(dataset_dir: Path):
    """Set up a minimal sample dataset for testing."""
    print("\nCreating a minimal sample dataset for testing...")
    
    # Create necessary directories
    (dataset_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    
    # Create a sample dataset YAML
    data_yaml = {
        'path': str(dataset_dir.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'names': {
            0: 'gun',
            1: 'rifle',
            2: 'pistol',
            3: 'knife',
            4: 'other_weapon'
        },
        'download': None
    }
    
    # Save YAML file
    with open(dataset_dir / 'dataset.yaml', 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    print(f"\nSample dataset structure created at: {dataset_dir}")
    print("\nNote: This is just a placeholder. For better results, please:")
    print("1. Collect real gun images")
    print("2. Annotate them with bounding boxes")
    print("3. Organize them in the dataset directory")
    print("4. Run the training script")

if __name__ == "__main__":
    import yaml
    download_gun_dataset()
