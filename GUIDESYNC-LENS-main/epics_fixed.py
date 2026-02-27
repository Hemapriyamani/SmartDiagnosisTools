import cv2
import numpy as np
from ultralytics import YOLO
import time
from datetime import datetime
import requests
import json
import os
from dotenv import load_dotenv
import pyttsx3  # For text-to-speech
import threading

# Load environment variables
load_dotenv()

# Initialize YOLO model
# Using YOLOv8n (nano) model - you can also use YOLOv8s (small), YOLOv8m (medium), or YOLOv8l (large)
model = YOLO('yolov8n.pt')

# Initialize text-to-speech engine
tts_engine = pyttsx3.init()
tts_engine.setProperty('rate', 150)  # Speed of speech
tts_engine.setProperty('volume', 0.9)  # Volume (0.0 to 1.0)

# Voice alert lock to prevent overlapping speech
voice_lock = threading.Lock()
last_voice_time = 0
voice_cooldown = 2  # seconds between voice alerts

# Initialize camera
def initialize_camera():
    # Try different camera indices if needed
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise Exception("Could not open camera")
    return cap

# Function to speak text
def speak_text(text):
    # Voice is disabled
    return

# Function to send notification
def send_notification(object_type, confidence):
    # You can implement different notification methods here
    # For example, sending SMS, email, or pushing to a web service
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"ALERT: {object_type} detected at {timestamp} with confidence: {confidence:.2f}")
    
    # Example: Send to a webhook (replace with your webhook URL)
    webhook_url = os.getenv('WEBHOOK_URL')
    if webhook_url:
        payload = {
            "object_type": object_type,
            "confidence": float(confidence),
            "timestamp": timestamp
        }
        try:
            response = requests.post(webhook_url, json=payload)
            print(f"Notification sent: {response.status_code}")
        except Exception as e:
            print(f"Failed to send notification: {str(e)}")

def main():
    try:
        # Check for cell phone class specifically
        cell_phone_classes = {idx: name for idx, name in model.names.items() 
                             if name.lower() == "cell phone"}
        print(f"Cell phone class: {cell_phone_classes}")
        
        # Make sure we know the exact cell phone class ID
        cell_phone_id = None
        for idx, name in model.names.items():
            if name.lower() == "cell phone":
                cell_phone_id = idx
                print(f"Cell phone class ID: {idx}")
                break
                
        if cell_phone_id is None:
            print("WARNING: Cell phone class not found in model!")
            
        cap = initialize_camera()
        
        # Set camera resolution to higher values if supported
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        last_notification_time = 0
        notification_cooldown = 3  # Reduced cooldown time
        
        # Define ONLY cell phone as target
        target_objects = ['cell phone']
        
        # Add frame counter and FPS calculation
        frame_count = 0
        start_time = time.time()
        fps = 0
        
        # Set window size for display
        cv2.namedWindow('Mobile Phone Detection', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Mobile Phone Detection', 1280, 720)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
                
            # Update frame counter
            frame_count += 1
            
            # Calculate FPS every 10 frames
            if frame_count % 10 == 0:
                end_time = time.time()
                fps = 10 / (end_time - start_time)
                start_time = end_time

            # Create a copy of the frame for drawing
            display_frame = frame.copy()
            
            # Apply image enhancements to improve detection
            # 1. Resize to better match YOLO's expected input
            resized_frame = cv2.resize(frame, (640, 480))
            
            # 2. Apply slight blur to reduce noise
            processed_frame = cv2.GaussianBlur(resized_frame, (5, 5), 0)
            
            # 3. Enhance contrast
            lab = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            enhanced_lab = cv2.merge((cl, a, b))
            enhanced_frame = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
            
            # Run YOLOv8 inference with optimized threshold for plain surfaces
            results = model(enhanced_frame, conf=0.2)  # Slightly higher confidence for plain surfaces
            
            # Track detected objects for this frame
            detected_objects = set()
            
            # Process results directly for phone only
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # Get confidence and class
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    class_name = result.names[class_id]
                    
                    # ONLY process if it's a cell phone with adjusted notification threshold
                    if class_name == 'cell phone':
                        # Get box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                        
                        # Draw thicker red bounding box for phones
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                        
                        # Add filled background for text
                        text = f"MOBILE PHONE ({confidence:.2f})"
                        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                        cv2.rectangle(display_frame, (x1, y1-30), (x1+text_width, y1), (0, 0, 255), -1)
                        
                        # Add text in white
                        cv2.putText(display_frame, text, (x1, y1-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        
                        # Add to detected objects set
                        detected_objects.add(class_name)
                        
                        # Send notification if confidence is high enough (higher threshold for plain surfaces)
                        current_time = time.time()
                        if confidence > 0.25 and (current_time - last_notification_time) > notification_cooldown:
                            send_notification(class_name, confidence)
                            last_notification_time = current_time
            
            # Add title and info to the frame
            cv2.putText(display_frame, "MOBILE PHONE DETECTION SYSTEM", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Display info about detection
            y_position = 60
            cv2.putText(display_frame, "Detecting: MOBILE PHONES ONLY", 
                       (10, y_position), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                       
            # Add FPS display
            cv2.putText(display_frame, f"FPS: {fps:.1f}", 
                       (display_frame.shape[1] - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Display detection messages at the bottom of the screen
            y_position = display_frame.shape[0] - 30
            if detected_objects:
                # Add warning background
                warning_text = "MOBILE PHONE DETECTED"
                (text_width, text_height), _ = cv2.getTextSize(warning_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
                cv2.rectangle(display_frame, (10, y_position-40), (10+text_width+20, y_position+10), (0, 0, 255), -1)
                cv2.putText(display_frame, warning_text,
                          (20, y_position), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            else:
                # Show "No phones detected" message
                status_text = "NO MOBILE PHONES DETECTED"
                (text_width, text_height), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
                cv2.rectangle(display_frame, (10, y_position-40), (10+text_width+20, y_position+10), (0, 255, 0), -1)
                cv2.putText(display_frame, status_text,
                          (20, y_position), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Display the frame
            cv2.imshow('Mobile Phone Detection', display_frame)

            # Break loop on 'q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except Exception as e:
        print(f"An error occurred: {str(e)}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main() 