import os
import shutil
import yaml
from pathlib import Path

def setup_dataset_structure():
    """Set up the directory structure for the gun detection dataset."""
    # Base directories
    base_dir = Path("gun_detection_clean")
    
    # Create directories
    dirs = [
        base_dir / "images" / "train",
        base_dir / "images" / "val",
        base_dir / "images" / "test",
        base_dir / "labels" / "train",
        base_dir / "labels" / "val",
        base_dir / "labels" / "test"
    ]
    
    # Create directories if they don't exist
    for dir_path in dirs:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Create dataset YAML file
    data_yaml = {
        'path': str(base_dir.absolute()),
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
    with open(base_dir / 'dataset.yaml', 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    print(f"Dataset structure created at: {base_dir.absolute()}")
    print("\nNext steps:")
    print(f"1. Add your training images to: {base_dir / 'images/train'}")
    print(f"2. Add corresponding label files to: {base_dir / 'labels/train'}")
    print(f"3. Add validation images to: {base_dir / 'images/val'}")
    print(f"4. Add corresponding label files to: {base_dir / 'labels/val'}")
    print(f"5. Add test images to: {base_dir / 'images/test'}")
    print(f"6. Add corresponding label files to: {base_dir / 'labels/test'}")
    print("\nAfter adding your data, run: python train_improved.py")

if __name__ == "__main__":
    setup_dataset_structure()
