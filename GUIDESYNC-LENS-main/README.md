# AC Component Detection using YOLOv8 OBB

This project implements an Air Conditioner component detector using YOLOv8 with Oriented Bounding Box (OBB) support, which is well-suited for detecting rotated or angled objects.

## Features

- Oriented Bounding Box (OBB) detection for handling rotated AC components
- Support for images, videos, webcams, and batch processing
- Visualization with rotated bounding boxes
- Performance metrics display (FPS)
- Option to save output results

## Setup

1. Ensure you have Python 3.8+ installed
2. Install required packages:

```bash
pip install ultralytics opencv-python numpy torch
```

3. Make sure your class names file is present at `DATASET YOLO/classes.txt`

## Usage

### Basic Usage

```bash
python ac_detection_obb.py
```

This will run the detector using your default webcam.

### Command Line Arguments

- `--image PATH`: Run detection on a single image
- `--video PATH`: Run detection on a video file
- `--camera INDEX`: Run detection using a specific camera (default: 0)
- `--dir PATH`: Run detection on all images in a directory
- `--output PATH`: Path to save output results
- `--weights PATH`: Path to YOLOv8-OBB weights (default: yolov8n-obb.pt)
- `--conf FLOAT`: Confidence threshold (default: 0.25)
- `--classes PATH`: Path to class names file (default: DATASET YOLO/classes.txt)
- `--no-obb`: Disable OBB and use standard bounding box detection
- `--device {cpu,cuda}`: Device to run inference on (default: cpu)

### Examples

Run on a specific image:
```bash
python ac_detection_obb.py --image path/to/image.jpg
```

Run on a video file and save output:
```bash
python ac_detection_obb.py --video path/to/video.mp4 --output output.mp4
```

Process all images in a directory:
```bash
python ac_detection_obb.py --dir path/to/images --output path/to/output
```

Use a specific camera with CUDA acceleration:
```bash
python ac_detection_obb.py --camera 1 --device cuda
```

## Model

The default model is `yolov8n-obb.pt` which will be downloaded automatically on first run. You can specify a different model using the `--weights` parameter.

## Why OBB for AC Components?

Oriented Bounding Box detection is particularly useful for AC components because:

1. AC components are often installed at various angles
2. Standard bounding boxes waste space on rotated objects
3. OBB provides more precise localization of components
4. Better handling of overlapping components

## Controls

- Press 'q' to quit the application

## Note

The first time you run the script, it will download the YOLOv8-OBB model automatically. 