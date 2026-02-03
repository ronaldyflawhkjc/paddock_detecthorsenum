import os
import cv2
from ultralytics import YOLO
import torch
from tqdm import tqdm
import logging

# Configuration Parameters
IMAGE_FOLDER = "/home/ronald/pywork/streaming_paddock/v6/output/picture"
OUTPUT_FILE = "output_yolo.txt"
YOLO_MODEL_PATH = "./runs/exp2/weights/best.pt"  # Path to your custom YOLO model

# Suppress YOLO logging to keep output clean
logging.getLogger('ultralytics').setLevel(logging.ERROR)

# Initialize the YOLO model with your custom weights
yolo_model = YOLO(YOLO_MODEL_PATH)

# Define the valid class IDs (assuming 0-14 represent horse numbers)
VALID_CLASS_IDS = set(range(0, 15))  # Classes 0 to 14 inclusive

def process_image(image_path, file_number, model, results_dict):
    """
    Processes a single image: performs YOLO detection and extracts horse numbers based on class IDs.
    
    Args:
        image_path (str): Path to the image file.
        file_number (str): Identifier for the image file.
        model (YOLO): The YOLO model instance.
        results_dict (dict): Dictionary to store results.
    """
    try:
        # Read the image using OpenCV
        image = cv2.imread(image_path)
        if image is None:
            print(f"Warning: Unable to read image {image_path}. Skipping.")
            return

        # Perform inference using the YOLO model
        results = model(image)
        horses = []
        
        # Iterate over detections
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])  # Get class ID
                score = box.conf[0]        # Get confidence score
                
                # Check if the detected class ID is within the valid range and confidence is high enough
                if cls_id in VALID_CLASS_IDS and score >= 0.5:
                    horse_num = cls_id  # Directly use class ID as horse number
                    horses.append(horse_num)

        # Store results if 1 or 2 horses are detected
        if 1 <= len(horses) <= 2:
            results_dict[file_number] = horses

    except Exception as e:
        print(f"Error processing {image_path}: {e}")

def save_results_to_file(results_dict, output_file):
    """
    Saves the detection results to a text file.
    
    Args:
        results_dict (dict): Dictionary containing image identifiers and detected horse numbers.
        output_file (str): Path to the output text file.
    """
    try:
        with open(output_file, "w") as f:
            for file_number, numbers in sorted(results_dict.items()):
                numbers_str = ",".join(map(str, numbers))
                f.write(f"{file_number}: {numbers_str}\n")
        print(f"Results successfully saved to {output_file}")
    except Exception as e:
        print(f"Error writing to {output_file}: {e}")

def main():
    """
    Main function to process all images in the specified folder and save detection results.
    """
    results_dict = {}

    # Retrieve and sort all relevant image files
    image_files = [
        f for f in sorted(os.listdir(IMAGE_FOLDER))
        if f.lower().endswith(".jpg") and len(os.path.splitext(f)[0]) == 5
    ]

    # Process each image with a progress bar
    for filename in tqdm(image_files, desc="Processing Images"):
        file_number = os.path.splitext(filename)[0]  # Extract the file number
        image_path = os.path.join(IMAGE_FOLDER, filename)
        process_image(image_path, file_number, yolo_model, results_dict)

    # Save all results to the output file
    save_results_to_file(results_dict, OUTPUT_FILE)

if __name__ == "__main__":
    main()

