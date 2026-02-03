#!/bin/bash

# Define input video file and output folder
INPUT_FILE="hv.mp4"
OUTPUT_FOLDER="picture"

# Create the output folder if it doesn't exist
mkdir -p "$OUTPUT_FOLDER"

# Use ffmpeg to extract frames every 1 second
ffmpeg -i "$INPUT_FILE" -vf "fps=1" -qscale:v 2 "$OUTPUT_FOLDER/%05d.jpg"

echo "Frames extracted to $OUTPUT_FOLDER."
