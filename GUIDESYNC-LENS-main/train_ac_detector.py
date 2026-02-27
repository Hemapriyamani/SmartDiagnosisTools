import os
import shutil
import yaml
from ultralytics import YOLO
import argparse

def prepare_dataset_directory(dataset_main="DATASET MAIN", dataset_yolo="DATASET YOLO", output_dir="dataset"):
    """
    Prepare the dataset directory structure for YOLOv8 training
    """
    # Create directory structure
    os.makedirs(output_dir, exist_ok=True)
    
    # Define subdirectories
    train_dir = os.path.join(output_dir, "train")
    val_dir = os.path.join(output_dir, "val")
    
    for directory in [train_dir, val_dir]:
        os.makedirs(os.path.join(directory, "images"), exist_ok=True)
        os.makedirs(os.path.join(directory, "labels"), exist_ok=True)
    
    # Check if source directories exist
    if not os.path.exists(dataset_main):
        raise FileNotFoundError(f"Directory not found: {dataset_main}")
    if not os.path.exists(dataset_yolo):
        raise FileNotFoundError(f"Directory not found: {dataset_yolo}")
    
    # Load class names
    classes_file = os.path.join(dataset_yolo, "classes.txt")
    if not os.path.exists(classes_file):
        raise FileNotFoundError(f"Classes file not found: {classes_file}")
    
    with open(classes_file, 'r') as f:
        class_names = [line.strip() for line in f.readlines() if line.strip()]
    
    print(f"Loaded {len(class_names)} classes: {', '.join(class_names)}")
    
    # Get images from DATASET MAIN
    image_files = []
    for root, _, files in os.walk(dataset_main):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                image_files.append(os.path.join(root, file))
    
    print(f"Found {len(image_files)} images in {dataset_main}")
    
    # Get labels from DATASET YOLO/labels
    labels_dir = os.path.join(dataset_yolo, "labels")
    if not os.path.exists(labels_dir):
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")
    
    # Map between image filenames and label filenames
    # Extract base filenames from label files (removing any prefix hash)
    label_mapping = {}
    for label_file in os.listdir(labels_dir):
        if label_file.endswith('.txt'):
            # Extract the base name without extension
            parts = label_file.split('-')
            if len(parts) > 1:
                # Handle case with hash prefix like "0123abcd-imageD4_0048_42.txt"
                base_name = '-'.join(parts[1:]).rsplit('.', 1)[0]
            else:
                # Handle case without hash prefix
                base_name = label_file.rsplit('.', 1)[0]
            
            label_mapping[base_name] = os.path.join(labels_dir, label_file)
    
    print(f"Found {len(label_mapping)} label files in {labels_dir}")
    
    # Split data into train/val (80/20 split)
    import random
    random.shuffle(image_files)
    split_idx = int(len(image_files) * 0.8)
    train_images = image_files[:split_idx]
    val_images = image_files[split_idx:]
    
    print(f"Split dataset: {len(train_images)} training images, {len(val_images)} validation images")
    
    # Copy files to train/val directories
    copied_train = 0
    copied_val = 0
    
    # Process training images
    for img_path in train_images:
        # Get base filename without extension
        img_filename = os.path.basename(img_path)
        base_name = os.path.splitext(img_filename)[0]
        
        # Find matching label file
        label_found = False
        for pattern in [base_name, base_name.replace(' ', '_'), base_name.replace('(', '').replace(')', '')]:
            if pattern in label_mapping:
                # Copy image to train/images
                dst_img = os.path.join(train_dir, "images", img_filename)
                shutil.copy2(img_path, dst_img)
                
                # Copy label to train/labels with the SAME filename as the image (but .txt extension)
                label_path = label_mapping[pattern]
                dst_label = os.path.join(train_dir, "labels", os.path.splitext(img_filename)[0] + ".txt")
                
                # Read the label content and write to the new file
                with open(label_path, 'r') as src_file:
                    label_content = src_file.read()
                    
                with open(dst_label, 'w') as dst_file:
                    dst_file.write(label_content)
                
                copied_train += 1
                label_found = True
                break
    
    # Process validation images
    for img_path in val_images:
        # Get base filename without extension
        img_filename = os.path.basename(img_path)
        base_name = os.path.splitext(img_filename)[0]
        
        # Find matching label file
        label_found = False
        for pattern in [base_name, base_name.replace(' ', '_'), base_name.replace('(', '').replace(')', '')]:
            if pattern in label_mapping:
                # Copy image to val/images
                dst_img = os.path.join(val_dir, "images", img_filename)
                shutil.copy2(img_path, dst_img)
                
                # Copy label to val/labels with the SAME filename as the image (but .txt extension)
                label_path = label_mapping[pattern]
                dst_label = os.path.join(val_dir, "labels", os.path.splitext(img_filename)[0] + ".txt")
                
                # Read the label content and write to the new file
                with open(label_path, 'r') as src_file:
                    label_content = src_file.read()
                    
                with open(dst_label, 'w') as dst_file:
                    dst_file.write(label_content)
                
                copied_val += 1
                label_found = True
                break
    
    print(f"Copied {copied_train} training pairs and {copied_val} validation pairs")
    
    # Create dataset.yaml file
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    yaml_content = {
        'path': os.path.abspath(output_dir),
        'train': 'train/images',
        'val': 'val/images',
        'names': {i: name for i, name in enumerate(class_names)}
    }
    
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f, sort_keys=False)
    
    print(f"Created dataset YAML file at {yaml_path}")
    
    return yaml_path

def train_model(yaml_path, epochs=100, batch_size=16, img_size=640, model='yolov8n.pt'):
    """
    Train YOLOv8 model on the dataset
    """
    print(f"Training model with {epochs} epochs, batch size {batch_size}, image size {img_size}")
    print(f"Using base model: {model}")
    
    # Load a model
    yolo = YOLO(model)  # load a pretrained model
    
    # Train the model
    results = yolo.train(
        data=yaml_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        patience=30,  # Early stopping patience
        save=True,  # Save best model
        device='0' if yolo.device.type == 'cuda' else 'cpu',
        project='ac_detector',
        name='train',
        exist_ok=True,
        pretrained=True,
        optimizer='auto',
        verbose=True,
        seed=42,
        lr0=0.01  # Initial learning rate
    )
    
    print("Training complete!")
    return results

def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 model for AC component detection")
    
    # Dataset preparation
    parser.add_argument("--dataset-main", type=str, default="DATASET MAIN", help="Directory with source images")
    parser.add_argument("--dataset-yolo", type=str, default="DATASET YOLO", help="Directory with YOLO labels and classes")
    parser.add_argument("--output-dir", type=str, default="dataset", help="Directory to store processed dataset")
    parser.add_argument("--no-prepare", action="store_true", help="Skip dataset preparation and use existing YAML file")
    parser.add_argument("--yaml", type=str, help="Path to existing dataset YAML file (if --no-prepare)")
    
    # Training parameters
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--img-size", type=int, default=640, help="Image size")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base model to use")
    
    args = parser.parse_args()
    
    # Prepare dataset
    yaml_path = None
    if not args.no_prepare:
        yaml_path = prepare_dataset_directory(
            dataset_main=args.dataset_main, 
            dataset_yolo=args.dataset_yolo,
            output_dir=args.output_dir
        )
    else:
        if args.yaml and os.path.exists(args.yaml):
            yaml_path = args.yaml
        else:
            yaml_path = os.path.join(args.output_dir, "dataset.yaml")
            if not os.path.exists(yaml_path):
                raise FileNotFoundError(f"Dataset YAML file not found: {yaml_path}")
    
    # Train model
    train_model(
        yaml_path=yaml_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=args.img_size,
        model=args.model
    )

if __name__ == "__main__":
    main() 