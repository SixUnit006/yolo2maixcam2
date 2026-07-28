# 基于Python3.12.3精简版镜像构建
# Build based on Python 3.12.3 slim image
FROM python:3.12.3-slim

# 设置系统与Python运行环境变量
# Set system and Python environment variables
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

# 设置容器工作目录为/app
# Set container working directory to /app
WORKDIR /app

# 更新软件源并安装系统依赖库，清理缓存减小镜像体积
# Update apt source, install system dependencies and clean cache to reduce image size
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    wget \
    curl \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# 升级pip并安装CPU版本PyTorch相关库
# Upgrade pip and install CPU version of PyTorch related libraries
RUN pip install --upgrade pip && \
    pip install \
    torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cpu

# 安装指定版本的ultralytics框架及依赖
# Install specified version of ultralytics framework and dependencies
RUN pip install \
    ultralytics==8.4.60 \
    ultralytics-thop==2.0.18

# 安装 ONNX 导出所需依赖（固定版本以确保兼容性）
# Install ONNX export dependencies (fixed versions for compatibility)
RUN pip install \
    onnx==1.22.0 \
    onnxslim==0.1.94 \
    onnxruntime==1.28.0

# 执行环境完整性检测
# Run environment inspection check
RUN yolo checks

# 切换工作目录至/workspace
# Switch working directory to /workspace
WORKDIR /workspace

# 容器默认启动命令为bash终端
# Default startup command for container is bash shell
CMD ["/bin/bash"]
