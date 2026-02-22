import cv2
import torch
import numpy as np
from pathlib import Path

def test_gun_detection():
    # Check if CUDA is available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    try:
        # Load the model (using a model that's better at detecting weapons)
        from ultralytics import YOLO
        
        # Try to load a pre-trained model that's good for weapon detection
        model = YOLO('yolov8x.pt')  # Using a larger model for better accuracy
        
        # Define weapon classes we want to detect
        WEAPON_CLASSES = [
            'pistol', 'gun', 'knife', 'rifle', 'firearm', 'handgun', 'revolver',
            'shotgun', 'assault rifle', 'machine gun', 'sword', 'dagger'
        ]
        
        print("Model loaded successfully!")
        print("Looking for weapons:", ", ".join(WEAPON_CLASSES))
        
        # Open webcam
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("\nPress 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Make a copy of the frame for drawing
            display_frame = frame.copy()
            
            # Run inference with higher confidence threshold
            results = model(frame, conf=0.6, verbose=False)
            
            # Process detections
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # Get class name
                    cls_id = int(box.cls[0])
                    cls_name = result.names[cls_id].lower()
                    
                    # Only process if it's a weapon class
                    if any(weapon in cls_name for weapon in WEAPON_CLASSES):
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        
                        # Draw bounding box with red color for weapons
                        color = (0, 0, 255)  # Red
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                        
                        # Add label with confidence
                        label = f"{cls_name} {conf:.2f}"
                        cv2.putText(display_frame, label, (x1, y1 - 10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                        
                        # Add warning text
                        cv2.putText(display_frame, "WEAPON DETECTED!", (50, 50),
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            
            # Display the frame
            cv2.imshow('Gun Detection System', display_frame)
            
            # Break the loop on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except Exception as e:
        print(f"Error: {e}")
        print("\nIt seems some packages are missing. Please install them with:")
        print("pip install opencv-python ultralytics torch torchvision")
    
    finally:
        if 'cap' in locals():
            cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    test_gun_detection()
