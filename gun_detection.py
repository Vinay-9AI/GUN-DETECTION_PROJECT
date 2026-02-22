import cv2
import numpy as np
from ultralytics import YOLO
import os
import time

class GunDetector:
    def __init__(self, model_path='yolov8n.pt', conf_threshold=0.6, iou_threshold=0.4):
        """Initialize the gun detector with YOLOv8 model"""
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.model = self._load_model(model_path)
        
    def _load_model(self, model_path):
        """Load the YOLOv8 model"""
        print(f"Loading model from {model_path}...")
        try:
            model = YOLO(model_path)
            print("Model loaded successfully!")
            return model
        except Exception as e:
            print(f"Error loading model: {e}")
            return None
    
    def detect(self, frame):
        """Detect guns in a frame"""
        if self.model is None:
            return frame, []
            
        # Run inference
        results = self.model(
            frame, 
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False
        )
        
        detections = []
        
        # Process results
        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            
            for box, score, class_id in zip(boxes, scores, class_ids):
                class_name = self.model.names.get(class_id, str(class_id))
                
                # Look for gun-related objects (expanded list of weapon-related classes)
                weapon_keywords = ['gun', 'pistol', 'rifle', 'knife', 'sword', 'weapon', 'firearm']
                is_weapon = any(keyword in str(class_name).lower() for keyword in weapon_keywords)
                
                # Also check for objects that might be held like guns (cellphones, drills, etc.)
                false_positives = ['cell phone', 'phone', 'drill', 'hairdryer', 'remote', 'toothbrush']
                is_false_positive = any(fp in str(class_name).lower() for fp in false_positives)
                
                if (is_weapon and not is_false_positive) or score > 0.8:
                    x1, y1, x2, y2 = map(int, box)
                    detections.append({
                        'box': (x1, y1, x2, y2),
                        'score': float(score),
                        'class_name': class_name
                    })
        
        return frame, detections
    
    def draw_detections(self, frame, detections):
        """Draw detection boxes on the frame"""
        for detection in detections:
            x1, y1, x2, y2 = detection['box']
            score = detection['score']
            class_name = detection['class_name']
            
            # Draw bounding box (red for high confidence, orange for medium)
            color = (0, 0, 255) if score > 0.75 else (0, 165, 255)  # Red or Orange
            thickness = 3 if score > 0.75 else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Add label with confidence
            confidence_color = (0, 255, 0) if score > 0.8 else (0, 255, 255)  # Green or Yellow
            label = f"{class_name.upper()} {score:.2f}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - 25), (x1 + w, y1), (0, 0, 255), -1)
            cv2.putText(frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame

def process_webcam():
    """Process webcam feed for gun detection"""
    detector = GunDetector()
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Press 'q' to quit")
    
    try:
        while True:
            start_time = time.time()
            
            # Read frame
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture frame")
                break
            
            # Detect guns
            frame, detections = detector.detect(frame)
            
            # Draw detections
            frame = detector.draw_detections(frame, detections)
            
            # Calculate FPS
            fps = 1.0 / (time.time() - start_time)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display frame
            cv2.imshow('Gun Detection', frame)
            
            # Break on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\nStopping detection...")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Resources released")

if __name__ == "__main__":
    process_webcam()
