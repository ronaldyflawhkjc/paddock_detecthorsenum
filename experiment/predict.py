from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from ultralytics import YOLO
import torch
from torchvision import transforms, models
from PIL import Image
import cv2
import numpy as np
import logging
import os

# Configuration Parameters
YOLO_MODEL_PATH = "yolov5su.pt"  # Pretrained YOLO model
CUSTOM_MODEL_PATH = "model.pth"  # Path to the custom-trained number recognition model
TARGET_CLASS = "horse"          # Target object to detect
NUM_CLASSES = 15                # Number of classes in the custom-trained model

# Suppress YOLO logging
logging.getLogger('ultralytics').setLevel(logging.ERROR)

# Initialize FastAPI app
app = FastAPI()

# Stage 1: Initialize YOLO Model
print("Loading YOLO model...")
yolo_model = YOLO(YOLO_MODEL_PATH)

# Retrieve class names from YOLO and identify the target class ID
class_names = yolo_model.names
target_class_id = None

for cls_id, cls_name in class_names.items():
    if cls_name.lower() == TARGET_CLASS.lower():
        target_class_id = cls_id
        break

if target_class_id is None:
    raise ValueError(f"Class '{TARGET_CLASS}' not found in the YOLO model's class names.")
print(f"Target class '{TARGET_CLASS}' ID: {target_class_id}")

# Stage 2: Initialize Custom Number Recognition Model
print("Loading custom number recognition model...")
device = torch.device('cuda:1' if torch.cuda.device_count() > 1 else 'cuda:0')

# Load EfficientNet architecture and modify the classifier for NUM_CLASSES
number_model = models.efficientnet_b0(weights=None)
num_features = number_model.classifier[1].in_features
number_model.classifier[1] = torch.nn.Linear(num_features, NUM_CLASSES)

# Load model weights
number_model.load_state_dict(torch.load(CUSTOM_MODEL_PATH))
number_model = number_model.to(device)
number_model.eval()

# Define image transformations for the custom model
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Function to predict the number on a horse using the custom model
def predict_number(image):
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = number_model(image)
        _, predicted = torch.max(outputs, 1)
    return predicted.item()

# Main processing function
def process_image(image_path, model, target_class_id):
    try:
        # Read the image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to read image: {image_path}")

        # Run YOLO inference
        results = model(image)
        horses = []

        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                score = box.conf[0]

                # Filter by target class and confidence threshold
                if cls == target_class_id and score >= 0.5:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    w = x2 - x1
                    h = y2 - y1

                    # Ensure bounding box dimensions are valid
                    height, width, _ = image.shape
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(width, x2)
                    y2 = min(height, y2)

                    if w < 20 or h < 20:  # Ignore small detections
                        continue

                    # Crop the detected horse region
                    cropped_image = image[y1:y2, x1:x2]
                    cropped_image_pil = Image.fromarray(cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB))

                    # Predict the number on the horse
                    horse_num = predict_number(cropped_image_pil)
                    horses.append({"number": horse_num, "confidence": float(score), "bbox": [x1, y1, x2, y2]})

        return horses

    except Exception as e:
        raise RuntimeError(f"Error processing image: {e}")

# FastAPI Endpoint
@app.post("/detect/")
async def detect_horses(file: UploadFile = File(...)):
    """
    Endpoint to detect horses and predict their numbers in an uploaded image.
    """
    try:
        # Save the uploaded file
        contents = await file.read()
        temp_file_path = f"/tmp/{file.filename}"
        with open(temp