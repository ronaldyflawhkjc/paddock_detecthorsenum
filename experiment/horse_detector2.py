import cv2
import os
from ultralytics import YOLO

# Configuration Parameters
IMAGE_FOLDER = "/home/ronald/pywork/streaming_paddock/v3/output/picture"
OUTPUT_FILE = "output.txt"
OUTPUT_IMAGE_FOLDER = "/home/ronald/pywork/streaming_paddock/v5/output/processed_pictures"
CROPPED_IMAGE_FOLDER = "/home/ronald/pywork/streaming_paddock/v5/output/horse_num"

# Create the output folders if they don't exist
os.makedirs(OUTPUT_IMAGE_FOLDER, exist_ok=True)
os.makedirs(CROPPED_IMAGE_FOLDER, exist_ok=True)

# Initialize YOLOv5 model
model = YOLO("yolov5s.pt")  # Automatically downloads the model if not present

# Define the target class for detection
TARGET_CLASS = "horse"

# Retrieve class names from the model
class_names = model.names
target_class_id = None

# Identify the class ID corresponding to the target class ('horse')
for cls_id, cls_name in class_names.items():
    if cls_name.lower() == TARGET_CLASS.lower():
        target_class_id = cls_id
        break

if target_class_id is None:
    print(f"Class '{TARGET_CLASS}' not found in the model's class names.")
    exit(1)

def process_image(image_path, file_number, output_file, model, target_class_id):
    try:
        image = cv2.imread(image_path)
        if image is None:
            print(f"Warning: Unable to read image {image_path}. Skipping.")
            return False

        results = model(image)
        horses = []

        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                score = box.conf[0]
                if cls == target_class_id and score >= 0.5:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    w = x2 - x1
                    h = y2 - y1
                    
                    height, width, _ = image.shape
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(width, x2)
                    y2 = min(height, y2)

                    if w < 20 or h < 20:
                        continue

                    cropped_image = image[y1:y2, x1:x2]
                    cropped_image_path = os.path.join(CROPPED_IMAGE_FOLDER, f"{file_number}.jpg")
                    cv2.imwrite(cropped_image_path, cropped_image)

                    horses.append({
                        'bbox': (x1, y1, w, h),
                        'score': score
                    })

        if len(horses) in [1, 2]:
            with open(output_file, "a") as f:
                f.write(f"{file_number}\n")
                for horse in horses:
                    x, y, w, h = horse['bbox']
                    f.write(f"{x},{y},{w},{h}\n")

            bbox_strings = []
            for horse in horses:
                x, y, w, h = horse['bbox']
                bbox_strings.extend([str(x), str(y), str(w), str(h)])
                
                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                label = f"{TARGET_CLASS} ({horse['score']:.2f})"
                cv2.putText(image, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 0), 2)

            bbox_info = "_".join(bbox_strings)
            new_filename = f"{file_number}_{bbox_info}.jpg"
            output_image_path = os.path.join(OUTPUT_IMAGE_FOLDER, new_filename)
            
            cv2.imwrite(output_image_path, image)
            print(f"Processed and saved: {output_image_path}")

        else:
            print(f"Image {file_number}.jpg: Detected {len(horses)} horses. Skipping.")

        return False

    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return False

def main():
    open(OUTPUT_FILE, "w").close()

    for filename in sorted(os.listdir(IMAGE_FOLDER)):
        if filename.lower().endswith(".jpg") and len(filename.split('.')[0]) == 5:
            file_number = filename.split('.')[0]
            image_path = os.path.join(IMAGE_FOLDER, filename)
            process_image(image_path, file_number, OUTPUT_FILE, model, target_class_id)

    print("Processing completed.")

if __name__ == "__main__":
    main()