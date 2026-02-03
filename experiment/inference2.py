import os
import csv
from ultralytics import YOLO

# Load the YOLO model
model = YOLO('./runs/exp2/weights/best.pt')  # Update this path to where your best.pt is located

# Directory containing images
image_dir = '/home/ronald/pywork/detect_horse/yolo_ds/images/val/'

# Output CSV file
output_csv = './detection_results.csv'  # Update this path as needed

# Open CSV file for writing
with open(output_csv, mode='w', newline='') as csvfile:
    csvwriter = csv.writer(csvfile)
    
    # Write CSV header
    csvwriter.writerow(['Image', 'Class', 'Confidence'])

    # Loop through each file in the directory
    for filename in os.listdir(image_dir):
        if filename.endswith('.jpg') or filename.endswith('.png'):  # Check for image files
            image_path = os.path.join(image_dir, filename)
            
            # Perform inference
            results = model(image_path)
            
            # Process results
            for result in results:
                for detection in result.boxes:
                    class_id = int(detection.cls)
                    class_name = model.names[class_id]
                    confidence = detection.conf  # Confidence score

                    # Write results to CSV
                    csvwriter.writerow([filename, class_name, confidence])

print(f"Detection results saved to {output_csv}")

