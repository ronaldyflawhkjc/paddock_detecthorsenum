import os
from PIL import Image

data_dir = './horse_num'
output_dir = './yolo_ds'
image_output_dir = os.path.join(output_dir, 'images')
label_output_dir = os.path.join(output_dir, 'labels')

os.makedirs(image_output_dir, exist_ok=True)
os.makedirs(label_output_dir, exist_ok=True)

# Create label files
for class_id in range(15):  # Assuming 15 classes
    class_dir = os.path.join(data_dir, str(class_id))
    for filename in os.listdir(class_dir):
        if filename.endswith('.jpg') or filename.endswith('.png'):
            img_path = os.path.join(class_dir, filename)
            img = Image.open(img_path)
            width, height = img.size

            # YOLO format: <class_id> <x_center> <y_center> <width> <height>
            label = f"{class_id} 0.5 0.5 1.0 1.0"

            # Save label file
            label_filename = os.path.splitext(filename)[0] + '.txt'
            label_path = os.path.join(label_output_dir, label_filename)
            with open(label_path, 'w') as f:
                f.write(label)

            # Copy images to output directory
            img.save(os.path.join(image_output_dir, filename))