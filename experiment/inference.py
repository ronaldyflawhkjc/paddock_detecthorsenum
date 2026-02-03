from ultralytics import YOLO

# Load the model
model = YOLO('./runs/exp2/weights/best.pt')  # Update this path to where your best.pt is located

# Perform inference on an image
results = model('/home/ronald/pywork/detect_horse/yolo_ds/images/val/20027.jpg')  # Update this path to your image file

# Print results
#results.show()  # This will display the image with detections
# Extract and print class names
for result in results:
    for detection in result.boxes:
        class_id = int(detection.cls)
        class_name = model.names[class_id]
        print(f"Detected class: {class_name}")
