FROM pytorch/pytorch:2.7.0-cuda12.6-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_NO_CACHE_DIR=1
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/root/.cache/huggingface

RUN apt-get update && apt-get install -y \
    bash \
    ffmpeg \
    git \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY thirdparty/sam3 /opt/sam3-build

RUN pip install --upgrade pip && \
    pip install -e /opt/sam3-build einops pycocotools

WORKDIR /3dgs_pipe/thirdparty/sam3
