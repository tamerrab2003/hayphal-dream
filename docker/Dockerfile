# Hyphal-Dream Docker Image
# CUDA 12.1 + PyTorch + Diffusers + ComfyUI companion

FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda

# System dependencies
RUN apt-get update && apt-get install -y     python3.10 python3-pip python3.10-dev     git wget curl ffmpeg libsm6 libxext6     libgl1-mesa-glx libglib2.0-0     && rm -rf /var/lib/apt/lists/*

# Set Python 3.10 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1
RUN update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# Upgrade pip
RUN pip install --upgrade pip setuptools wheel

# PyTorch with CUDA 12.1
RUN pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0     --index-url https://download.pytorch.org/whl/cu121

# Install Hyphal-Dream
WORKDIR /app
COPY . /app/
RUN pip install -e ".[all]"

# Download default model (optional, can be done at runtime)
# RUN python -c "from hyphal_dream import HyphalDream; HyphalDream(model_name='wan_t2v_1.3b')"

# Expose API port
EXPOSE 8000

# Default command
CMD ["hyphal-dream", "serve", "--host", "0.0.0.0", "--port", "8000"]
