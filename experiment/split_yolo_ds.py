import os
import shutil
from sklearn.model_selection import train_test_split

data_dir = './yolo_ds/images'
output_dir = './yolo_ds'
train_dir = os.path.join(output_dir, 'images/train')
val_dir = os.path.join(output_dir, 'images/val')
train_label_dir = os.path.join(output_dir, 'labels/train')
val_label_dir = os.path.join(output_dir, 'labels/val')

os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)
os.makedirs(train_label_dir, exist_ok=True)
os.makedirs(val_label_dir, exist_ok=True)

# Gather all image and label file paths
image_files = [f for f in os.listdir(data_dir) if f.endswith('.jpg') or f.endswith('.png')]
label_files = [f.replace('.jpg', '.txt').replace('.png', '.txt') for f in image_files]

# Split into train and validation sets
train_images, val_images, train_labels, val_labels = train_test_split(
    image_files, label_files, test_size=0.2, random_state=42
)

# Move files to respective directories
for img, lbl in zip(train_images, train_labels):
    shutil.move(os.path.join(data_dir, img), os.path.join(train_dir, img))
    shutil.move(os.path.join(output_dir, 'labels', lbl), os.path.join(train_label_dir, lbl))

for img, lbl in zip(val_images, val_labels):
    shutil.move(os.path.join(data_dir, img), os.path.join(val_dir, img))
    shutil.move(os.path.join(output_dir, 'labels', lbl), os.path.join(val_label_dir, lbl))