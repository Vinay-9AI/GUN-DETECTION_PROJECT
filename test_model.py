import cv2
import numpy as np
import torch
from pathlib import Path
from ultralytics import YOLO
from typing import List, Dict, Tuple, Optional

class GunDetectionTester:
    def __init__(self, model_path: str, conf_threshold: float = 0.5):
        """
        Initialize the Gun Detection Tester.
        
        Args:
            model_path: Path to the trained YOLOv8 model
            conf_threshold: Confidence threshold for detections
        """
        self.conf_threshold = conf_threshold
        self.model = self._load_model(model_path)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Class names
        self.classes = {
            0: 'gun',
            1: 'rifle',
            2: 'pistol',
            3: 'knife',
            4: 'other_weapon'
        }
    
    def _load_model(self, model_path: str):
        """Load the YOLOv8 model."""
        try:
            print(f"Loading model from {model_path}...")
            model = YOLO(model_path)
            model.to(self.device)
            print("Model loaded successfully!")
            return model
        except Exception as e:
            print(f"Error loading model: {e}")
            return None
    
    def test_image(self, image_path: str, output_dir: str = 'runs/detect'):
        """
        Test the model on a single image.
        
        Args:
            image_path: Path to the input image
            output_dir: Directory to save the output image
        """
        if not self.model:
            print("Model not loaded!")
            return
        
        # Read the image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Could not read image {image_path}")
            return
        
        # Run inference
        results = self.model(
            image,
            conf=self.conf_threshold,
            iou=0.45,
            imgsz=640,
            device=self.device
        )
        
        # Process results
        for result in results:
            # Draw detections
            image_with_detections = self._draw_detections(
                image.copy(), 
                result.boxes
            )
            
            # Save the output image
            output_path = Path(output_dir) / f"detect_{Path(image_path).name}"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_path), image_with_detections)
            print(f"Results saved to {output_path}")
            
            # Show the image
            cv2.imshow('Gun Detection', image_with_detections)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    
    def test_webcam(self, camera_id: int = 0):
        """
        Test the model on webcam feed.
        
        Args:
            camera_id: Camera device ID
        """
        if not self.model:
            print("Model not loaded!")
            return
        
        # Open the webcam
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_id}")
            return
        
        print("\n=== Gun Detection Started ===")
        print("Press 'q' to quit")
        print("Press 's' to save current frame")
        
        try:
            while True:
                # Read frame
                ret, frame = cap.read()
                if not ret:
                    print("Error: Failed to capture frame")
                    break
                
                # Run inference
                results = self.model(
                    frame,
                    conf=self.conf_threshold,
                    iou=0.45,
                    imgsz=640,
                    device=self.device
                )
                
                # Draw detections
                for result in results:
                    frame_with_detections = self._draw_detections(
                        frame.copy(), 
                        result.boxes
                    )
                
                # Show the frame
                cv2.imshow('Gun Detection', frame_with_detections)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):  # Quit
                    break
                elif key == ord('s'):  # Save frame
                    timestamp = cv2.getTickCount()
                    filename = f'detection_{timestamp}.jpg'
                    cv2.imwrite(filename, frame_with_detections)
                    print(f"Frame saved as {filename}")
        
        except KeyboardInterrupt:
            print("\nStopping detection...")
        except Exception as e:
            print(f"Error during detection: {e}")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("\n=== Detection Stopped ===")
    
    def _draw_detections(self, image: np.ndarray, boxes) -> np.ndarray:
        """Draw detection boxes and labels on the image."""
        for box in boxes:
            # Get box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            
            # Get class name
            class_name = self.classes.get(cls_id, f"class_{cls_id}")
            
            # Draw bounding box
            color = (0, 0, 255)  # Red
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            # Add label
            label = f"{class_name} {conf:.2f}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(image, (x1, y1 - 20), (x1 + w, y1), color, -1)
            cv2.putText(
                image, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
            )
        
        return image

def main():
    import argparse
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Test Gun Detection Model')
    parser.add_argument('--model', type=str, default='runs/train/weights/best.pt',
                        help='Path to the trained model')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to the input image')
    parser.add_argument('--webcam', action='store_true',
                        help='Use webcam for testing')
    parser.add_argument('--conf', type=float, default=0.5,
                        help='Confidence threshold')
    
    args = parser.parse_args()
    
    # Initialize the tester
    tester = GunDetectionTester(args.model, args.conf)
    
    # Run the appropriate test
    if args.image:
        tester.test_image(args.image)
    elif args.webcam:
        tester.test_webcam()
    else:
        print("Please specify --image or --webcam")

if __name__ == "__main__":
    main()
