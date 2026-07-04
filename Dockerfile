FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies required for Kokoro audio processing and phone synthesis
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    espeak-ng \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Pre-install CPU-optimized PyTorch before handling requirements to save time & image space
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Copy and install the rest of your dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]