# Distributed ML System Dockerfile
# Multi-stage build for PySpark + PyTorch + Ray

# Stage 1: Base with CUDA
FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    openjdk-11-jdk \
    python3.10 \
    python3.10-dev \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Set Java home for Spark
ENV JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
ENV PATH=$JAVA_HOME/bin:$PATH

# Set Python as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# Stage 2: Python dependencies
FROM base AS python-deps

WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Install Python packages
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Stage 3: Application
FROM python-deps AS app

WORKDIR /app

# Copy source code
COPY src/ ./src/
COPY tests/ ./tests/
COPY configs/ ./configs/
COPY scripts/ ./scripts/
COPY main.py .
COPY pytest.ini .

# Create directories for data and checkpoints
RUN mkdir -p /app/data /app/checkpoints /app/ray_results

# Environment variables for distributed training
ENV MASTER_ADDR=localhost
ENV MASTER_PORT=29500
ENV WORLD_SIZE=1
ENV RANK=0
ENV LOCAL_RANK=0

# Expose ports
EXPOSE 8888  # Jupyter
EXPOSE 4040  # Spark UI
EXPOSE 6379  # Ray
EXPOSE 8265  # Ray Dashboard

# Default command
CMD ["python", "main.py", "--mode", "full-demo"]

# Development stage
FROM app AS development

# Install development dependencies
RUN pip install --no-cache-dir \
    jupyter \
    jupyterlab \
    ipywidgets \
    matplotlib \
    seaborn \
    plotly

# Expose Jupyter port
EXPOSE 8888

# Start Jupyter by default in dev mode
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]

# Testing stage
FROM app AS testing

# Run tests
CMD ["python", "-m", "pytest", "tests/", "-v", "--cov=src", "--cov-report=html"]
