FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y python3.11 python3.11-venv python3-pip git ffmpeg curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY backend /app/backend
WORKDIR /app/backend
RUN pip install --upgrade pip && pip install torch==2.3.0 torchvision --index-url https://download.pytorch.org/whl/cu121 && pip install -e '.[tribe,clip]'
EXPOSE 8000
CMD ["neurodiffusion-server"]
