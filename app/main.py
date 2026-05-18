import time
import io
import os
from contextlib import asynccontextmanager # Added for lifespan
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from inference import InferencePipeline
import torch

# print(torch.__version__)
# print(torch.version.cuda)
# print(torch.cuda.get_device_name(0))

# Configuration
CHECKPOINT_PATH = os.getenv("CHECKPOINT_PATH","clip_gpt2_model_checkpoints/clip_gpt2/best_model.pt")
TOKENIZER_PATH = os.getenv("TOKENIZER_PATH","clip_prepared_data/gpt2_tokenizer")
PROCESSOR_PATH = os.getenv("PROCESSOR_PATH","clip_prepared_data/clip_image_processor")
DEVICE = "cuda" if os.getenv("USE_CUDA", "false").lower() == "true" else "cpu"

# Initialize Pipeline
pipeline = None

# Modern Lifespan approach (Replaces @app.on_event("startup"))
@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    try:
        pipeline = InferencePipeline(
            checkpoint_path=CHECKPOINT_PATH,
            tokenizer_path=TOKENIZER_PATH,
            processor_path=PROCESSOR_PATH,
            device=DEVICE
        )
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
    
    yield # The app runs while it's yielded
    
    # You can add teardown code here if needed (e.g., clearing VRAM)
    print("Shutting down model...")

# Initialize app with lifespan
app = FastAPI(lifespan=lifespan)

# Ensure static directory exists
if not os.path.exists("static"):
    os.makedirs("static")

# Mount the static directory so assets can be served
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def read_index():
    return FileResponse("static/index.html")

# Health Check Endpoint
@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Read image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        
        start_time = time.time()
        
        # Run inference for all requested strategies
        results = pipeline.predict(image, strategies=["greedy", "beam_3", "beam_5"])
        
        latency = time.time() - start_time
        
        return {
            "results": results,
            "latency": f"{latency:.3f}s"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)