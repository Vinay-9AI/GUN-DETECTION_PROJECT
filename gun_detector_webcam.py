import cv2
from ultralytics import YOLO
import numpy as np

def main():
    # Load the YOLOv8 model
    model = YOLO('yolov8x.pt')  # Using the larger model for better accuracy
    
    # Open the webcam (0 is usually the default webcam)
    cap = cv2.VideoCapture(0)
    
    # Check if the webcam is opened correctly
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Set the window name
    window_name = "Gun Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    try:
        while True:
            # Read a frame from the webcam
            ret, frame = cap.read()
            
            # If frame is not read correctly, break the loop
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Run YOLOv8 inference on the frame
            results = model(frame, conf=0.5)  # Confidence threshold of 0.5
            
            # Get the annotated frame
            annotated_frame = results[0].plot()
            
            # Display the annotated frame
            cv2.imshow(window_name, annotated_frame)
            
            # Break the loop if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except Exception as e:
        print(f"An error occurred: {e}")
    
    finally:
        # Release the webcam and close all windows
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
