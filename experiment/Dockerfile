# Use an official NVIDIA CUDA base image with Ubuntu 22.04 and CUDA 11.8
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV LC_ALL=C.UTF-8
ENV LANG=C.UTF-8

# Update and install Python 3.10 and other dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-distutils \
    python3-pip \
    git \
    curl \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set Python3 to point to Python 3.10
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1

# Upgrade pip
RUN python3 -m pip install --upgrade pip

# Install specific versions to avoid conflicts
RUN pip install numpy==1.23.5 pillow==10.3.0

# Install PyTorch 2.2.2 with CUDA 11.8 support
RUN pip install torch==2.2.2+cu118 torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118

# Install Ultralytics YOLOv8 via pip
RUN pip install ultralytics

# Set the working directory
WORKDIR /app

# Default command to keep the container running (can be overridden)
CMD ["bash"]