import os
from ultralytics import YOLO
from collections import defaultdict

# Load the YOLO model
model = YOLO('./runs/exp2/weights/best.pt')  # Update this path to where your best.pt is located

# Directories
image_dir = '/home/ronald/pywork/detect_horse/yolo_ds/images/val/'
label_dir = '/home/ronald/pywork/detect_horse/yolo_ds/labels/val/'

# Initialize counters
correct_predictions = defaultdict(int)
total_predictions = defaultdict(int)
total_correct = 0
total_samples = 0
image_count_per_class = defaultdict(int)

# Loop through each image file
for filename in os.listdir(image_dir):
    if filename.endswith('.jpg') or filename.endswith('.png'):
        image_path = os.path.join(image_dir, filename)
        label_path = os.path.join(label_dir, filename.replace('.jpg', '.txt').replace('.png', '.txt'))

        # Perform inference
        results = model(image_path)

        # Read ground truth labels
        with open(label_path, 'r') as f:
            ground_truths = [line.strip().split() for line in f.readlines()]

        # Create a set of ground truth class IDs for comparison
        ground_truth_classes = {int(gt[0]) for gt in ground_truths}

        # Count each class occurrence in images
        for class_id in ground_truth_classes:
            image_count_per_class[class_id] += 1

        # Process results
        predicted_classes = set()
        for result in results:
            for detection in result.boxes:
                class_id = int(detection.cls)
                predicted_classes.add(class_id)

        # Compare predictions with ground truths
        for class_id in ground_truth_classes:
            total_samples += 1
            total_predictions[class_id] += 1
            if class_id in predicted_classes:
                correct_predictions[class_id] += 1
                total_correct += 1

# Calculate accuracy for each class
class_accuracies = {class_id: (correct_predictions[class_id] / total_predictions[class_id]) * 100 
                    for class_id in total_predictions}

# Calculate total accuracy
total_accuracy = (total_correct / total_samples) * 100

# Print results
print("Class Accuracies and Image Counts:")
for class_id, accuracy in class_accuracies.items():
    class_name = model.names[class_id]
    image_count = image_count_per_class[class_id]
    print(f"Class {class_id} ({class_name}): {accuracy:.2f}% accuracy, {image_count} images")

print(f"Total Accuracy: {total_accuracy:.2f}%")

