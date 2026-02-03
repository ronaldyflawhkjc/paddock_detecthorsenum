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
ANNOTATED_FOLDER = "/home/ronald/pywork/streaming_paddock/v6/output/annotated"  # Folder to save annotated images

# Ensure the annotated images folder exists
os.makedirs(ANNOTATED_FOLDER, exist_ok=True)

# Suppress YOLO logging to keep output clean
logging.getLogger('ultralytics').setLevel(logging.ERROR)

# Initialize the YOLO model with your custom weights
yolo_model = YOLO(YOLO_MODEL_PATH)

# Define the valid class IDs (assuming 0-14 represent horse numbers)
VALID_CLASS_IDS = set(range(0, 15))  # Classes 0 to 14 inclusive

# Define text properties for overlay
TEXT_COLOR = (0, 0, 255)  # Red for text
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 3  # Adjusted for larger font
FONT_THICKNESS = 5

def overlay_text_center(image, text_list):
    """
    Overlays the provided text list at the center of the image.

    Args:
        image (numpy.ndarray): The image on which to overlay text.
        text_list (list of str): List of text strings to overlay.
    """
    height, width, _ = image.shape

    # Calculate vertical positions based on the number of texts
    if len(text_list) == 1:
        positions = [(width // 2, height // 2)]
    elif len(text_list) == 2:
        positions = [
            (width // 2, height // 2 - 50),  # Slightly above center
            (width // 2, height // 2 + 50)   # Slightly below center
        ]
    else:
        # For more than 2 texts, distribute them vertically
        spacing = height // (len(text_list) + 1)
        positions = [(width // 2, spacing * (i + 1)) for i in range(len(text_list))]

    for text, pos in zip(text_list, positions):
        # Get the text size
        (text_width, text_height), baseline = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)
        
        # Calculate the bottom-left corner of the text
        text_x = pos[0] - text_width // 2
        text_y = pos[1] + text_height // 2

        # Optional: Add a background rectangle for better visibility
        cv2.rectangle(
            image,
            (text_x - 10, text_y - text_height - 10),
            (text_x + text_width + 10, text_y + baseline + 10),
            (255, 255, 255),  # White background
            cv2.FILLED
        )

        # Put the text on the image
        cv2.putText(
            image,
            text,
            (text_x, text_y),
            FONT,
            FONT_SCALE,
            TEXT_COLOR,
            FONT_THICKNESS,
            cv2.LINE_AA
        )

def process_image(image_path, file_number, model, results_dict):
    """
    Processes a single image: performs YOLO detection, overlays numbers at center,
    displays the image, and saves annotated images.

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

        # Remove duplicate detections
        horses = list(set(horses))

        # Store results if 1 or 2 horses are detected
        if 1 <= len(horses) <= 2:
            results_dict[file_number] = horses

            # Prepare text list for overlay
            text_list = [f"{num}" for num in horses]

            # Overlay the numbers at the center of the image
            overlay_text_center(image, text_list)

            # Save the annotated image to the ANNOTATED_FOLDER
            annotated_image_path = os.path.join(ANNOTATED_FOLDER, os.path.basename(image_path))
            cv2.imwrite(annotated_image_path, image)

            # Display the annotated image in a window
            cv2.imshow('Horse Number', image)

            # Wait for 1 ms and check if 'q' is pressed to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Exiting display.")
                cv2.destroyAllWindows()
                exit()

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

    if not image_files:
        print("No valid image files found in the specified folder.")
        return

    print(f"Found {len(image_files)} images. Starting processing...")

    # Process each image with a progress bar
    for filename in tqdm(image_files, desc="Processing Images"):
        file_number = os.path.splitext(filename)[0]  # Extract the file number
        image_path = os.path.join(IMAGE_FOLDER, filename)
        process_image(image_path, file_number, yolo_model, results_dict)

    # Save all results to the output file
    save_results_to_file(results_dict, OUTPUT_FILE)

    # Inform the user and wait for 'q' to be pressed to close all windows
    print("Processing complete. Press 'q' in the image window to exit.")
    # Keep the window open until 'q' is pressed
    while True:
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Destroy all OpenCV windows
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
