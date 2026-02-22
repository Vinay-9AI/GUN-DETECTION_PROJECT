import cv2
import numpy as np
from ultralytics import YOLO
import os
from typing import List, Dict, Tuple, Optional

class GunDetector:
    def __init__(self, model_path: str = None, conf_threshold: float = 0.65, iou_threshold: float = 0.5):
        """
        Initialize the Gun Detector with a pre-trained YOLOv8 model.
        
        Args:
            model_path: Path to the pre-trained model. If None, will use the base YOLOv8n model.
            conf_threshold: Confidence threshold for detections (higher = more strict).
            iou_threshold: IoU threshold for NMS (higher = more aggressive suppression).
        """
        # Higher confidence threshold to reduce false positives
        self.conf_threshold = conf_threshold
        # Slightly higher IoU threshold for better suppression of overlapping boxes
        self.iou_threshold = iou_threshold
        
        # Load the model
        self.model = self._load_model(model_path)
        
        # Define weapon classes with more specific naming
        self.weapon_classes = {
            0: 'pistol',
            1: 'knife',
            2: 'rifle',
            3: 'shotgun',
            4: 'assault rifle',
            5: 'handgun',
            6: 'sword',
            7: 'explosive',
            8: 'machine gun',
            9: 'revolver',
            10: 'submachine gun'
        }
        
        # Minimum size for detection (width * height in pixels)
        self.min_detection_size = 1000  # Ignore very small detections
        
        # Aspect ratio constraints for guns (width/height)
        self.min_aspect_ratio = 1.5  # Minimum width/height ratio
        self.max_aspect_ratio = 8.0  # Maximum width/height ratio
    
    def _load_model(self, model_path: str = None):
        """Load the YOLOv8 model from the given path or download the base model."""
        try:
            if model_path and os.path.exists(model_path):
                print(f"Loading model from {model_path}...")
                model = YOLO(model_path)
            else:
                print("Loading base YOLOv8 model...")
                model = YOLO('yolov8n.pt')
                print("Note: For better accuracy, use a model fine-tuned on weapon detection.")
            
            print("Model loaded successfully!")
            return model
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return None
    
    def _is_valid_detection(self, box: tuple, class_name: str) -> bool:
        """Check if detection meets size and aspect ratio constraints."""
        x1, y1, x2, y2 = box
        width = x2 - x1
        height = y2 - y1
        
        # Skip if too small
        if width * height < self.min_detection_size:
            return False
            
        # Check aspect ratio (guns are typically longer than they are wide)
        aspect_ratio = width / max(height, 1)  # Avoid division by zero
        if not (self.min_aspect_ratio <= aspect_ratio <= self.max_aspect_ratio):
            return False
            
        # Additional class-specific checks can be added here
        return True

    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        """
        Detect weapons in the given frame with enhanced filtering.
        
        Args:
            frame: Input image (BGR format)
            
        Returns:
            Tuple containing:
                - Frame with detections drawn
                - List of filtered detection dictionaries with 'box', 'confidence', and 'class_name'
        """
        if self.model is None:
            print("Model not loaded!")
            return frame, []
        
        # Run inference with optimized parameters
        results = self.model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
            agnostic_nms=True,  # Class-agnostic NMS
            max_det=20,         # Maximum number of detections per image
            classes=[0, 2, 3, 4, 5, 8, 10]  # Only detect weapon-like classes
        )
        
        detections = []
        
        # Process results with filtering
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                
                # Get class name
                class_name = self.weapon_classes.get(class_id, f"class_{class_id}")
                
                # Create detection dictionary
                detection = {
                    'box': (x1, y1, x2, y2),
                    'confidence': conf,
                    'class_name': class_name
                }
                
                # Apply filtering
                if self._is_valid_detection(detection['box'], class_name):
                    detections.append(detection)
        
        # Draw detections on the frame
        frame_with_detections = self._draw_detections(frame.copy(), detections)
        
        return frame_with_detections, detections
    
    def _draw_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """Draw detection boxes and labels on the frame with enhanced visualization."""
        for det in detections:
            x1, y1, x2, y2 = det['box']
            conf = det['confidence']
            class_name = det['class_name']
            
            # Calculate box dimensions
            width = x2 - x1
            height = y2 - y1
            
            # Draw bounding box with different colors based on confidence
            if conf > 0.8:  # High confidence
                color = (0, 0, 255)  # Red
                thickness = 3
            elif conf > 0.6:  # Medium confidence
                color = (0, 165, 255)  # Orange
                thickness = 2
            else:  # Low confidence
                color = (0, 255, 255)  # Yellow
                thickness = 1
            
            # Draw the rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Add a filled rectangle for the label
            label = f"{class_name.upper()} {conf*100:.1f}%"
            (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            
            # Ensure the label is within frame bounds
            y1_label = max(y1 - 5, label_h + 5)
            
            # Draw the label background
            cv2.rectangle(
                frame, 
                (x1, y1_label - label_h - 5), 
                (x1 + label_w + 5, y1_label + 5),
                color, -1  # Filled rectangle
            )
            
            # Draw the text
            cv2.putText(
                frame, label, 
                (x1 + 2, y1_label - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                (255, 255, 255),  # White text
                1, cv2.LINE_AA
            )
            
            # Add a small crosshair at the center of the detection
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            crosshair_size = min(width, height) // 4
            cv2.drawMarker(
                frame, 
                (center_x, center_y), 
                (0, 255, 0),  # Green crosshair
                cv2.MARKER_CROSS, 
                crosshair_size, 
                2, 
                cv2.LINE_AA
            )
        
        return frame
    
    def detect_webcam(self, camera_id: int = 0, window_name: str = 'Gun Detection'):
        """
        Run real-time gun detection on webcam feed with performance optimizations.
        
        Args:
            camera_id: Camera device ID (default: 0 for default camera)
            window_name: Name of the display window
        """
        # Initialize video capture
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_id}")
            return
        
        # Set camera resolution for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        # Initialize FPS counter
        prev_frame_time = 0
        fps_list = []
        
        print("\n=== Gun Detection Started ===")
        print("Press 'q' to quit")
        print("Press 's' to save current frame")
        print("Press 'd' to toggle debug mode")
        
        debug_mode = False
        frame_count = 0
        
        try:
            while True:
                # Start timer
                start_time = cv2.getTickCount()
                
                # Read frame
                ret, frame = cap.read()
                if not ret:
                    print("Error: Failed to capture frame")
                    break
                
                # Skip frames for better performance (process every other frame)
                frame_count += 1
                if frame_count % 2 != 0:
                    continue
                
                # Resize frame for faster processing
                display_frame = cv2.resize(frame, (0, 0), fx=0.8, fy=0.8)
                
                # Detect weapons
                frame_with_detections, detections = self.detect(display_frame)
                
                # Calculate FPS
                current_time = cv2.getTickCount()
                time_diff = (current_time - start_time) / cv2.getTickFrequency()
                fps = 1.0 / time_diff
                fps_list.append(fps)
                if len(fps_list) > 10:  # Keep last 10 FPS readings
                    fps_list.pop(0)
                avg_fps = sum(fps_list) / len(fps_list)
                
                # Add status bar
                status_bar = np.zeros((30, frame_with_detections.shape[1], 3), dtype=np.uint8)
                cv2.rectangle(status_bar, (0, 0), (frame_with_detections.shape[1], 30), (40, 40, 40), -1)
                
                # Add FPS and detection info
                status_text = f"FPS: {avg_fps:.1f} | Detections: {len(detections)} | Debug: {'ON' if debug_mode else 'OFF'}"
                cv2.putText(
                    status_bar, status_text,
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, (0, 255, 0), 1, cv2.LINE_AA
                )
                
                # Add warning if weapons detected
                if detections:
                    warning_text = "WARNING: WEAPON DETECTED!"
                    text_size = cv2.getTextSize(warning_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
                    cv2.rectangle(
                        status_bar,
                        (status_bar.shape[1] - text_size[0] - 20, 5),
                        (status_bar.shape[1] - 5, 25),
                        (0, 0, 200), -1
                    )
                    cv2.putText(
                        status_bar, warning_text,
                        (status_bar.shape[1] - text_size[0] - 10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
                    )
                
                # Combine status bar with frame
                frame_with_status = np.vstack((status_bar, frame_with_detections))
                
                # Show debug info if enabled
                if debug_mode and detections:
                    debug_text = f"Detected: {', '.join([d['class_name'] for d in detections])}"
                    cv2.putText(
                        frame_with_status, debug_text,
                        (10, frame_with_status.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA
                    )
                
                # Display the frame
                cv2.imshow(window_name, frame_with_status)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):  # Quit
                    break
                elif key == ord('s'):  # Save frame
                    timestamp = cv2.getTickCount()
                    filename = f'detection_{timestamp}.jpg'
                    cv2.imwrite(filename, frame_with_status)
                    print(f"Frame saved as {filename}")
                elif key == ord('d'):  # Toggle debug mode
                    debug_mode = not debug_mode
                    print(f"Debug mode {'enabled' if debug_mode else 'disabled'}")
        
        except KeyboardInterrupt:
            print("\nStopping detection...")
        except Exception as e:
            print(f"Error during detection: {e}")
        finally:
            # Release resources
            cap.release()
            cv2.destroyAllWindows()
            print("\n=== Detection Stopped ===")
            if fps_list:
                print(f"Average FPS: {sum(fps_list)/len(fps_list):.1f}")
            print("Resources released")

if __name__ == "__main__":
    # Example usage
    detector = GunDetector()
    detector.detect_webcam()
