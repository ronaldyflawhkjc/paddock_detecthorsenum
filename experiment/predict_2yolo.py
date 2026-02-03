import os
import csv
from ultralytics import YOLO
import cv2
from PIL import Image
from tqdm import tqdm

# Configuration Parameters
IMAGE_FOLDER = "/home/ronald/pywork/streaming_paddock/v6/output/picture"
OUTPUT_FILE = "output.txt"

# Paths to the YOLO models
GENERAL_YOLO_WEIGHTS = "yolov5s.pt"  # Pretrained YOLO model for detecting horses
CUSTOM_YOLO_WEIGHTS = "./runs/exp2/weights/best.pt"  # Custom trained YOLO model for number detection

# Confidence thresholds
HORSE_CONFIDENCE_THRESHOLD = 0.5
NUMBER_CONFIDENCE_THRESHOLD = 0.5

# Initialize YOLO models
print("Loading YOLO models...")
general_yolo = YOLO(GENERAL_YOLO_WEIGHTS)
number_yolo = YOLO(CUSTOM_YOLO_WEIGHTS)
print("YOLO models loaded successfully.")

def process_image(image_path, general_model, number_model, results_dict):
    """
    Processes a single image:
    1. Detects horses using the general YOLO model.
    2. For each detected horse, crops the image and detects numbers using the custom YOLO model.
    3. Saves the detected numbers to the results dictionary.
    """
    try:
        # Read the image using OpenCV
        image = cv2.imread(image_path)
        if image is None:
            print(f"Warning: Unable to read image {image_path}. Skipping.")
            return

        # Perform detection using the general YOLO model
        general_results = general_model(image)

        horses = []

        # Iterate over detections
        for result in general_results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                confidence = box.conf[0].item()
                class_name = general_model.names.get(cls_id, "unknown")

                # Check if the detected class is 'horse' and meets the confidence threshold
                if class_name.lower() == "horse" and confidence >= HORSE_CONFIDENCE_THRESHOLD:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    
                    # Ensure the bounding box is within image boundaries
                    height, width, _ = image.shape
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(width, x2)
                    y2 = min(height, y2)
                    
                    # Calculate width and height of the bounding box
                    w = x2 - x1
                    h = y2 - y1
                    
                    # Filter out very small detections
                    if w < 20 or h < 20:
                        continue

                    # Crop the horse from the image
                    cropped_image = image[y1:y2, x1:x2]
                    cropped_image_pil = Image.fromarray(cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB))

                    # Perform number detection on the cropped horse image
                    number_results = number_model(cropped_image_pil)

                    detected_numbers = []

                    for number_result in number_results:
                        for number_box in number_result.boxes:
                            number_confidence = number_box.conf[0].item()
                            if number_confidence >= NUMBER_CONFIDENCE_THRESHOLD:
                                # Assuming the number class IDs correspond to actual numbers
                                number_cls_id = int(number_box.cls[0])
                                number_class_name = number_model.names.get(number_cls_id, "unknown")
                                detected_numbers.append(number_class_name)

                    if detected_numbers:
                        horses.extend(detected_numbers)

        # If 1 or 2 numbers are detected, save them
        if len(horses) in [1, 2]:
            file_number = os.path.splitext(os.path.basename(image_path))[0]
            results_dict[file_number] = horses

    except Exception as e:
        print(f"Error processing {image_path}: {e}")

def save_results_to_file(results_dict, output_file):
    """
    Saves the detection results to a text file.
    Each line contains the image identifier and the detected numbers.
    """
    try:
        with open(output_file, "w") as f:
            for file_number, numbers in sorted(results_dict.items()):
                numbers_str = ",".join(map(str, numbers))
                f.write(f"{file_number}: {numbers_str}\n")
        print(f"Detection results saved to {output_file}")
    except Exception as e:
        print(f"Error saving results to file: {e}")

def main():
    """
    Main function to process all images and save the detection results.
    """
    results_dict = {}

    # Get a sorted list of image files with 5-character filenames and .jpg extension
    image_files = [
        f for f in sorted(os.listdir(IMAGE_FOLDER))
        if f.lower().endswith(".jpg") and len(os.path.splitext(f)[0]) == 5
    ]

    if not image_files:
        print("No valid image files found in the specified folder.")
        return

    print(f"Found {len(image_files)} images. Starting processing...")

    # Process each image with a progress bar
    for filename in tqdm(image_files, desc="Processing Images"):
        image_path = os.path.join(IMAGE_FOLDER, filename)
        process_image(image_path, general_yolo, number_yolo, results_dict)

    # Save all results to the output file
    save_results_to_file(results_dict, OUTPUT_FILE)

if __name__ == "__main__":
    main()
