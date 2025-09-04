FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

# System packages + Python
RUN apt-get update && apt-get install -y \
    git \
    ffmpeg \
    libsm6 \
    libxext6 \
    python3 \
    python3-pip \
 && rm -rf /var/lib/apt/lists/*

# Workdir
WORKDIR /app
RUN ln -s /usr/bin/python3 /usr/bin/python

# Install requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source files
COPY . .

# Hugging Face token (set in RunPod or docker run command)
ENV HUGGINGFACE_TOKEN=""

CMD ["python", "-u", "handler.py"]
