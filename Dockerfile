# Use lightweight Python 3.10 base image
FROM python:3.10-slim

# Prevent Python from writing .pyc files
ENV PYTHONDONTWRITEBYTECODE=1

# Ensure logs appear immediately in Docker console
ENV PYTHONUNBUFFERED=1

# Hugging Face cache directory
# Prevents repeated model downloads
ENV HF_HOME=/app/huggingface_cache

# Environment variables used inside main.py
# These paths MUST match your actual project structure
ENV CHECKPOINT_PATH="clip_gpt2_model_checkpoints/clip_gpt2/best_model.pt"
ENV TOKENIZER_PATH="clip_prepared_data/gpt2_tokenizer"
ENV PROCESSOR_PATH="clip_prepared_data/clip_image_processor"


# Set work directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Create static directory if it doesn't exist (handled in main.py but good for clarity)
RUN mkdir -p static

# Expose port
EXPOSE 8000

# Healthcheck for container orchestration systems
# Marks container unhealthy if app is unreachable
HEALTHCHECK CMD curl --fail http://localhost:8000/ || exit 1

# Start FastAPI server using Uvicorn
# workers=1 avoids loading multiple copies of the model
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]