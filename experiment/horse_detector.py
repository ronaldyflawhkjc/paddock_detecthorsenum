import cv2
import os
from ultralytics import YOLO

# Paths Configuration
IMAGE_FOLDER = "/home/ronald/pywork/video_gstreamer/v3/output/picture"
OUTPUT_FILE = "output.txt"
OUTPUT_IMAGE_FOLDER = "/home/ronald/pywork/streaming_paddock/v5/output/processed_pictures"

# Create the output image folder if it doesn't exist
os.makedirs(OUTPUT_IMAGE_FOLDER, exist_ok=True)

# Initialize YOLOv5 model (using the pre-trained COCO model)
model = YOLO("yolov5s.pt")  # Automatically downloads the model if not present

# Define the target class
TARGET_CLASS = "horse"

# Retrieve class names from the model
class_names = model.names
target_class_id = None

# Find the class ID for 'horse'
for cls_id, cls_name in class_names.items():
    if cls_name.lower() == TARGET_CLASS.lower():
        target_class_id = cls_id
        break

if target_class_id is None:
    print(f"Class '{TARGET_CLASS}' not found in the model's class names.")
    exit(1)

# Function to process each image
def process_image(image_path, file_number, output_file, model, target_class_id):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Warning: Unable to read image {image_path}. Skipping.")
        return False  # Continue processing

    # Perform inference
    results = model(image)

    # Filter detections for the target class
    horses = []
    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])
            score = box.conf[0]
            if cls == target_class_id and score >= 0.5:
                # Extract bounding box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w = x2 - x1
                h = y2 - y1
                horses.append((x1, y1, w, h, score))

    if len(horses) in [1, 2]:
        # Append file number to output file
        with open(output_file, "a") as f:
            f.write(f"{file_number}\n")
            for horse in horses:
                x, y, w, h, _ = horse
                f.write(f"{x},{y},{w},{h}\n")

        # Draw bounding boxes on the image
        for horse in horses:
            x, y, w, h, score = horse
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label = f"{TARGET_CLASS}: {score:.2f}"
            cv2.putText(image, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 2)

        # Save the processed image
        output_image_path = os.path.join(OUTPUT_IMAGE_FOLDER, f"{file_number}.jpg")
        cv2.imwrite(output_image_path, image)
        print(f"Processed and saved: {output_image_path}")

    else:
        print(f"Image {file_number}.jpg: Detected {len(horses)} horses. Skipping.")

    return False  # Continue processing

# Clear the output file at the start
open(OUTPUT_FILE, "w").close()

# Iterate over all files in the image folder
for filename in sorted(os.listdir(IMAGE_FOLDER)):
    if filename.lower().endswith(".jpg") and len(filename.split('.')[0]) == 5:
        file_number = filename.split('.')[0]
        image_path = os.path.join(IMAGE_FOLDER, filename)
        process_image(image_path, file_number, OUTPUT_FILE, model, target_class_id)

print("Processing completed.")