import cv2
import numpy as np
from ultralytics import YOLO
import time
import os
import argparse
from pathlib import Path
import random

# Define colors for different classes (BGR format)
COLORS = [
    (0, 255, 0),     # CAPACITOR - Green
    (0, 0, 255),     # Crompton AC - Blue
    (255, 0, 0),     # FanDrum - Red
    (255, 255, 0),   # Filter Layer - Yellow
    (255, 0, 255),   # Open the Honeycomb Filter panel - Magenta
]

def load_class_names(file_path="DATASET YOLO/classes.txt"):
    """Load class names from file"""
    try:
        with open(file_path, 'r') as f:
            class_names = [line.strip() for line in f.readlines()]
        return class_names
    except FileNotFoundError:
        print(f"Warning: Class names file not found at {file_path}")
        return ["unknown"]

def initialize_model(weights_path="yolov8n.pt", device="cpu", conf_threshold=0.25):
    """Initialize YOLOv8 model"""
    try:
        # Load model
        model = YOLO(weights_path)
        # Set device
        model = model.to(device)
        print(f"Model loaded from {weights_path} (using {device})")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Attempting to download YOLOv8 model...")
        try:
            # Try to download the model
            model = YOLO("yolov8n.pt")
            model = model.to(device)
            print(f"Model downloaded and loaded successfully (using {device})")
            return model
        except Exception as e2:
            print(f"Error downloading model: {e2}")
            exit(1)

def process_frame(frame, model, class_names, conf_threshold=0.25):
    """Process a single frame and return annotated image"""
    # Create a copy of the frame for drawing
    annotated_frame = frame.copy()
    
    # Run YOLOv8 inference
    results = model(frame, conf=conf_threshold, verbose=False)[0]
    
    # Get detections
    for i, det in enumerate(results.boxes.data):
        # For standard boxes: x1, y1, x2, y2, conf, cls
        x1, y1, x2, y2, conf, cls = det
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        conf = float(conf)
        class_id = int(cls)
        
        # Skip if class_id is out of range
        if class_id >= len(class_names):
            continue
            
        # Get class name
        class_name = class_names[class_id]
        
        # Determine color
        color = COLORS[class_id % len(COLORS)]
        
        # Draw bounding box
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
        
        # Create label with class name and confidence
        label = f"{class_name}: {conf:.2f}"
        
        # Get size of text for background rectangle
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        
        # Draw background rectangle for text
        cv2.rectangle(
            annotated_frame, 
            (x1, y1 - text_height - 10), 
            (x1 + text_width + 10, y1), 
            color, 
            -1
        )
        
        # Add text
        cv2.putText(
            annotated_frame, 
            label, 
            (x1 + 5, y1 - 5), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.6, 
            (255, 255, 255), 
            2
        )
    
    return annotated_frame, results

def run_detection_on_video(source=0, output=None, model=None, class_names=None, conf_threshold=0.25):
    """Run detection on video source"""
    print(f"Attempting to open camera/video: {source}")
    
    # Initialize video capture
    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        # If source is a number or a string that can be converted to a number, treat as camera index
        try:
            print(f"Opening camera with index: {int(source)}")
            cap = cv2.VideoCapture(int(source))
            source_is_camera = True
        except Exception as e:
            print(f"Error opening camera: {e}")
            return
    else:
        # Otherwise treat as a file path
        try:
            print(f"Opening video file: {source}")
            cap = cv2.VideoCapture(source)
            source_is_camera = False
        except Exception as e:
            print(f"Error opening video file: {e}")
            return
    
    # Check if video opened successfully
    if not cap.isOpened():
        print(f"Error: Could not open video source {source}")
        print("Available cameras:")
        # Try to list available cameras
        for i in range(5):  # Try camera indices 0-4
            test_cap = cv2.VideoCapture(i)
            if test_cap.isOpened():
                print(f"  Camera {i} is available")
                test_cap.release()
            else:
                print(f"  Camera {i} is not available")
        return
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print(f"Video properties: {width}x{height} @ {fps}fps")
    
    if fps == 0:  # Sometimes FPS isn't available, default to 30
        fps = 30
    
    # Initialize video writer if output is specified
    if output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output, fourcc, fps, (width, height))
    else:
        out = None
    
    # Create window
    try:
        print("Creating display window")
        cv2.namedWindow('AC Component Detection', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('AC Component Detection', 1280, 720)
    except Exception as e:
        print(f"Error creating window: {e}")
        cap.release()
        return
    
    # Performance metrics
    frame_count = 0
    start_time = time.time()
    fps_display = 0
    
    print(f"Starting detection. Press 'q' to quit.")
    
    try:
        while True:
            # Read frame
            try:
                ret, frame = cap.read()
            except Exception as e:
                print(f"Error reading frame: {e}")
                break
                
            if not ret:
                if source_is_camera:
                    print("Error reading from camera. Retrying...")
                    # For cameras, retry instead of breaking
                    continue
                else:
                    # For video files, break when we reach the end
                    print("End of video file reached.")
                    break
            
            # Update frame counter
            frame_count += 1
            
            if frame_count == 1:
                print(f"First frame successfully read. Shape: {frame.shape}")
            
            # Calculate FPS
            if frame_count % 10 == 0:
                end_time = time.time()
                fps_display = 10 / (end_time - start_time)
                start_time = end_time
                print(f"Processing at {fps_display:.1f} FPS")
            
            # Process frame
            try:
                annotated_frame, results = process_frame(frame, model, class_names, conf_threshold)
                
                # If any detections, log them
                if len(results.boxes.data) > 0:
                    print(f"Frame {frame_count}: Detected {len(results.boxes.data)} objects")
                    for i, det in enumerate(results.boxes.data):
                        x1, y1, x2, y2, conf, cls = det
                        class_id = int(cls)
                        if class_id < len(class_names):
                            print(f"  - {class_names[class_id]}: confidence {float(conf):.2f}")
            except Exception as e:
                print(f"Error processing frame: {e}")
                print(f"Exception details: {type(e).__name__}: {str(e)}")
                continue  # Try to continue with next frame
            
            # Add FPS counter
            cv2.putText(
                annotated_frame,
                f"FPS: {fps_display:.1f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )
            
            # Display title
            cv2.putText(
                annotated_frame,
                "Air Conditioner Component Detection",
                (width // 2 - 250, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2
            )
            
            # Write frame to output video if specified
            if out:
                out.write(annotated_frame)
            
            # Display the frame
            try:
                cv2.imshow('AC Component Detection', annotated_frame)
            except Exception as e:
                print(f"Error displaying frame: {e}")
                break
            
            # Break loop on 'q' press
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("User pressed 'q'. Exiting.")
                break
    
    except Exception as e:
        print(f"Error in detection loop: {e}")
    finally:
        # Release resources
        print("Releasing resources...")
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
        print("Detection finished.")

def run_detection_on_image(image_path, output=None, model=None, class_names=None, conf_threshold=0.25):
    """Run detection on a single image"""
    print(f"Running detection on image: {image_path}")
    
    # Read image
    try:
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Error: Could not read image {image_path}")
            return
    except Exception as e:
        print(f"Error reading image: {e}")
        return
    
    # Process image
    try:
        annotated_frame, results = process_frame(frame, model, class_names, conf_threshold)
        
        # Log detections
        if len(results.boxes.data) > 0:
            print(f"Detected {len(results.boxes.data)} objects")
            for i, det in enumerate(results.boxes.data):
                x1, y1, x2, y2, conf, cls = det
                class_id = int(cls)
                if class_id < len(class_names):
                    print(f"  - {class_names[class_id]}: confidence {float(conf):.2f}")
    except Exception as e:
        print(f"Error processing image: {e}")
        return
    
    # Add title
    cv2.putText(
        annotated_frame,
        "Air Conditioner Component Detection",
        (annotated_frame.shape[1] // 2 - 250, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )
    
    # Save output if specified
    if output:
        try:
            cv2.imwrite(output, annotated_frame)
            print(f"Output saved to {output}")
        except Exception as e:
            print(f"Error saving output: {e}")
    
    # Display the image
    try:
        cv2.namedWindow('AC Component Detection', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('AC Component Detection', 1280, 720)
        cv2.imshow('AC Component Detection', annotated_frame)
        print("Press any key to close the window.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"Error displaying image: {e}")

def detect_in_directory(dir_path, output_dir=None, model=None, class_names=None, conf_threshold=0.25):
    """Run detection on all images in a directory"""
    print(f"Running detection on images in directory: {dir_path}")
    
    # Create output directory if it doesn't exist
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # Get all image files in directory
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(Path(dir_path).glob(f'*{ext}'))
        image_files.extend(Path(dir_path).glob(f'*{ext.upper()}'))
    
    if not image_files:
        print(f"No image files found in {dir_path}")
        return
    
    print(f"Found {len(image_files)} image files")
    
    # Process each image
    for img_path in image_files:
        img_path = str(img_path)
        print(f"Processing {img_path}")
        
        # Set output path if output directory is specified
        out_path = None
        if output_dir:
            img_name = os.path.basename(img_path)
            out_path = os.path.join(output_dir, f"det_{img_name}")
        
        # Run detection
        run_detection_on_image(img_path, out_path, model, class_names, conf_threshold)

def main():
    parser = argparse.ArgumentParser(description="AC Component Detector using YOLOv8")
    
    # Input source
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--image", type=str, help="Path to input image")
    input_group.add_argument("--video", type=str, help="Path to input video")
    input_group.add_argument("--camera", type=int, default=0, help="Camera device index")
    input_group.add_argument("--dir", type=str, help="Directory containing images to process")
    
    # Other parameters
    parser.add_argument("--output", type=str, help="Path to output file or directory")
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="Path to YOLOv8 weights")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--classes", type=str, default="DATASET YOLO/classes.txt", help="Path to class names file")
    parser.add_argument("--device", type=str, choices=['cpu', 'cuda'], default="cpu", help="Device to run inference on")
    
    args = parser.parse_args()
    
    # Load class names
    class_names = load_class_names(args.classes)
    print(f"Loaded {len(class_names)} classes: {', '.join(class_names)}")
    
    # Initialize model
    model = initialize_model(args.weights, args.device, conf_threshold=args.conf)
    
    # Run detection based on input type
    if args.image:
        run_detection_on_image(args.image, args.output, model, class_names, args.conf)
    elif args.video:
        run_detection_on_video(args.video, args.output, model, class_names, args.conf)
    elif args.dir:
        detect_in_directory(args.dir, args.output, model, class_names, args.conf)
    else:
        # Default to camera
        run_detection_on_video(args.camera, args.output, model, class_names, args.conf)

if __name__ == "__main__":
    main() 