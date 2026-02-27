import cv2
import os
import time
from datetime import datetime
import argparse
import json

def create_dataset_directory(base_dir="dataset", class_names=None):
    """Create a directory structure for the dataset with optional class subdirectories"""
    # Create main directory if it doesn't exist
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
        print(f"Created dataset directory: {base_dir}")
    
    # Create a timestamped subdirectory for this capture session
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = os.path.join(base_dir, f"session_{timestamp}")
    os.makedirs(session_dir)
    print(f"Created session directory: {session_dir}")
    
    # Create subdirectories for each class if provided
    class_dirs = {}
    if class_names:
        for class_name in class_names:
            class_dir = os.path.join(session_dir, class_name)
            os.makedirs(class_dir)
            class_dirs[class_name] = class_dir
            print(f"Created class directory: {class_dir}")
    
    # Create metadata file to track session information
    metadata = {
        "session_id": f"session_{timestamp}",
        "created_at": datetime.now().isoformat(),
        "classes": class_names if class_names else ["default"],
        "image_count": 0
    }
    
    with open(os.path.join(session_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    
    return session_dir, class_dirs

def capture_images_with_labels(output_dir, class_dirs=None, num_images=100, delay=0.5, resolution=(1280, 720)):
    """Capture images with optional class labeling"""
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise Exception("Could not open camera")
    
    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
    
    # Create window
    cv2.namedWindow("Dataset Capture", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Dataset Capture", resolution[0], resolution[1])
    
    # Track counts for each class
    class_counts = {cls: 0 for cls in class_dirs.keys()} if class_dirs else {"default": 0}
    total_count = 0
    
    # Get the list of classes for keyboard shortcuts
    classes = list(class_dirs.keys()) if class_dirs else ["default"]
    current_class_idx = 0
    current_class = classes[current_class_idx]
    
    print(f"Starting to capture up to {num_images} images with {delay}s delay between shots")
    print("Press 'q' to quit, 's' to save current frame, 'c' to continue without delay")
    if len(classes) > 1:
        print(f"Press 'n' to cycle through classes: {', '.join(classes)}")
        print("Current class: " + current_class)
    
    try:
        while total_count < num_images:
            # Capture frame
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            # Display info on the frame
            status_text = f"Images: {total_count}/{num_images} | Class: {current_class} ({class_counts[current_class]})"
            cv2.putText(frame, status_text, (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            instruction_text = "Press 's' to save, 'q' to quit, 'n' to change class"
            cv2.putText(frame, instruction_text, (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Show the frame
            cv2.imshow("Dataset Capture", frame)
            
            # Wait for key press
            key = cv2.waitKey(1) & 0xFF
            
            # Process key presses
            save_frame = False
            
            if key == ord('s'):
                # Manual save
                save_frame = True
            elif key == ord('q'):
                # Quit
                print("Capture terminated by user")
                break
            elif key == ord('c'):
                # Continue without delay
                save_frame = True
            elif key == ord('n') and len(classes) > 1:
                # Cycle to next class
                current_class_idx = (current_class_idx + 1) % len(classes)
                current_class = classes[current_class_idx]
                print(f"Switched to class: {current_class}")
            else:
                # Auto-save after delay
                time.sleep(delay)
                ret, frame = cap.read()  # Get a fresh frame without overlay text
                if not ret:
                    print("Failed to grab frame")
                    break
                save_frame = True
            
            if save_frame:
                # Determine the save directory based on class
                if class_dirs and current_class in class_dirs:
                    save_dir = class_dirs[current_class]
                else:
                    save_dir = output_dir
                
                # Save the image
                filename = os.path.join(save_dir, f"{current_class}_{class_counts[current_class]:04d}.jpg")
                cv2.imwrite(filename, frame)
                print(f"Saved {filename}")
                
                # Update counts
                class_counts[current_class] += 1
                total_count += 1
    
    finally:
        # Release resources
        cap.release()
        cv2.destroyAllWindows()
    
    # Update metadata
    metadata_path = os.path.join(output_dir, "metadata.json")
    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        
        metadata["image_count"] = total_count
        metadata["class_counts"] = class_counts
        metadata["completed_at"] = datetime.now().isoformat()
        
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
    
    print(f"Captured {total_count} images in {output_dir}")
    for cls, count in class_counts.items():
        print(f"  - {cls}: {count} images")
    
    return total_count

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Capture images for a dataset with class labeling")
    parser.add_argument("--dir", type=str, default="dataset", help="Base directory for dataset")
    parser.add_argument("--num", type=int, default=50, help="Number of images to capture")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay between automatic captures in seconds")
    parser.add_argument("--resolution", type=str, default="1280x720", help="Camera resolution (WxH)")
    parser.add_argument("--classes", type=str, default="", help="Comma-separated list of class names")
    
    args = parser.parse_args()
    
    # Parse resolution
    try:
        width, height = map(int, args.resolution.split("x"))
        resolution = (width, height)
    except:
        print(f"Invalid resolution format: {args.resolution}. Using default 1280x720.")
        resolution = (1280, 720)
    
    # Parse classes
    class_names = [c.strip() for c in args.classes.split(",")] if args.classes else None
    if class_names and "" in class_names:
        class_names.remove("")
    
    # If no classes specified, use default classes for mobile phone detection
    if not class_names:
        class_names = ["phone", "no_phone"]
        print(f"No classes specified, using default classes: {', '.join(class_names)}")
    
    # Create dataset directory
    dataset_dir, class_dirs = create_dataset_directory(args.dir, class_names)
    
    # Capture the images
    capture_images_with_labels(dataset_dir, class_dirs, args.num, args.delay, resolution)
    
    print("Dataset capture complete!")
    print(f"Data saved in: {dataset_dir}")

if __name__ == "__main__":
    main() 