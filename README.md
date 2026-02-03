# Paddock Horse Detection and Number Recognition

A computer vision system for detecting horses in paddock images and recognizing their numbers using YOLO object detection and a custom-trained EfficientNet model.

## Overview

This project provides a two-stage detection system:
1. **Horse Detection**: Uses YOLOv5 to detect horses in images
2. **Number Recognition**: Uses a custom-trained EfficientNet-B0 model to recognize horse numbers (0-14)

The system is available as a FastAPI service for easy integration into other applications.

## Project Structure

```
paddock_detecthorsenum/
├── horse_num_api_v2/          # Production API service
│   ├── main.py                 # FastAPI application
│   ├── model.pth               # Custom number recognition model
│   ├── yolov5su.pt             # YOLO horse detection model
│   ├── requirements.txt        # API dependencies
│   ├── Dockerfile              # Docker configuration
│   ├── test_single.py          # Single image test script
│   └── test_batch.py           # Batch processing test script
├── experiment/                 # Experimental scripts and training
│   ├── horse_detector.py       # Horse detection scripts
│   ├── train*.py               # Training scripts
│   ├── inference*.py           # Inference scripts
│   ├── predict*.py             # Prediction scripts
│   ├── yolo_ds/                # YOLO dataset
│   └── horse_num/              # Training data (horse number images)
└── exp_detectstart/            # Detection start utilities
    ├── 1_convert.py            # Time-based filtering utility
    └── 2_findpaddock_start.py  # Paddock start detection
```

## Features

- **Horse Detection**: Detects horses in images using YOLOv5
- **Number Recognition**: Recognizes horse numbers (0-14) using EfficientNet-B0
- **REST API**: FastAPI-based service for easy integration
- **GPU Support**: CUDA-enabled for fast inference
- **Docker Support**: Containerized deployment with NVIDIA CUDA support
- **Batch Processing**: Support for processing multiple images

## Requirements

### System Requirements
- Python 3.8+
- CUDA-capable GPU (recommended) or CPU
- Docker (optional, for containerized deployment)

### Python Dependencies

#### API Service (`horse_num_api_v2/`)
- FastAPI
- Uvicorn
- Ultralytics (YOLO)
- PyTorch (with CUDA support)
- OpenCV
- NumPy
- Pillow

#### Experiment/Training (`experiment/`)
- PyTorch >= 1.10.0
- Torchvision >= 0.11.1
- Ultralytics
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Seaborn
- PyYAML

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd paddock_detecthorsenum
```

### 2. Install Dependencies

#### For API Service

```bash
cd horse_num_api_v2
pip install -r requirements.txt
```

#### For Training/Experiments

```bash
cd experiment
pip install -r requirements.txt
```

### 3. Download Models

Ensure the following model files are present:
- `yolov5su.pt` - YOLO model (will be downloaded automatically by Ultralytics)
- `model.pth` - Custom number recognition model (must be provided)

## Usage

### API Service

#### Start the API Server

```bash
cd horse_num_api_v2
uvicorn main:app --host 0.0.0.0 --port 9003
```

The API will be available at `http://localhost:9003`

#### API Endpoints

**POST `/detect/`**
- Upload an image to detect horses and recognize their numbers
- **Request**: Multipart form data with `file` field containing an image
- **Response**: JSON with detection results

Example response:
```json
{
  "status": "success",
  "detections": [
    {
      "number": 5,
      "confidence": 0.95,
      "bbox": [100, 150, 300, 400]
    }
  ]
}
```

#### Test the API

**Single Image Test:**
```bash
cd horse_num_api_v2
python test_single.py [image_number]
# Example: python test_single.py 00010
```

**Batch Test:**
```bash
python test_batch.py
```

### Docker Deployment

#### Build the Docker Image

```bash
cd horse_num_api_v2
docker build -t horse-detection-api .
```

#### Run the Container

```bash
docker run --gpus all -p 9003:9003 horse-detection-api
```

Note: Requires NVIDIA Docker runtime for GPU support.

### Training

The training scripts are located in the `experiment/` directory:

```bash
cd experiment
python train3_99.04P.py  # Example training script
```

### Inference

Run inference on images:

```bash
cd experiment
python inference3.py  # Example inference script
```

## Configuration

### Model Configuration

In `horse_num_api_v2/main.py`, you can adjust:

- `YOLO_MODEL_PATH`: Path to YOLO model (default: "yolov5su.pt")
- `CUSTOM_MODEL_PATH`: Path to number recognition model (default: "model.pth")
- `TARGET_CLASS`: Object class to detect (default: "horse")
- `NUM_CLASSES`: Number of classes in custom model (default: 15)
- Confidence threshold: Currently set to 0.5 in the code

### API Configuration

The API runs on port 9003 by default. You can change this in:
- Docker: `Dockerfile` CMD line
- Direct run: `uvicorn` command

## Model Details

### YOLO Model
- **Model**: YOLOv5 Small Ultra (yolov5su.pt)
- **Purpose**: Horse detection
- **Classes**: COCO dataset classes (horse is class 17)
- **Input**: Full image
- **Output**: Bounding boxes with confidence scores

### Number Recognition Model
- **Architecture**: EfficientNet-B0
- **Purpose**: Horse number classification
- **Classes**: 15 classes (numbers 0-14)
- **Input**: Cropped horse region (224x224)
- **Output**: Predicted horse number

## Performance

- Detection confidence threshold: 0.5
- Supports GPU acceleration for faster inference
- Typical inference time: < 1 second per image (on GPU)

## Development

### Project Components

1. **API Service** (`horse_num_api_v2/`): Production-ready FastAPI service
2. **Experiments** (`experiment/`): Training and development scripts
3. **Utilities** (`exp_detectstart/`): Helper scripts for data processing

### Adding New Features

- Modify `main.py` for API changes
- Add training scripts in `experiment/` directory
- Update `requirements.txt` when adding dependencies

## Troubleshooting

### GPU Not Detected
- Ensure CUDA is properly installed
- Check PyTorch CUDA installation: `python -c "import torch; print(torch.cuda.is_available())"`
- For Docker, ensure NVIDIA Docker runtime is installed

### Model Not Found
- Ensure `model.pth` is in the correct directory
- YOLO model will auto-download on first use

### API Connection Issues
- Check if the port (9003) is available
- Verify firewall settings
- Check Docker port mapping if using containers

## License

[Add your license information here]

## Contributing

[Add contribution guidelines here]

## Acknowledgments

- YOLOv5 by Ultralytics
- EfficientNet architecture
- FastAPI framework
