docker run --gpus all -it \
  -v "$(pwd)/yolo_ds:/app/yolo_ds" \
  -v "$(pwd)/runs:/app/runs" \
  yolov8-env