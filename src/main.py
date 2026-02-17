from fastapi import FastAPI, UploadFile, File, HTTPException
from contextlib import asynccontextmanager
import uvicorn

# Import our medical service logic
from src.services.ml_inference import load_ml_model, predict_image

# 1. THE LIFESPAN MANAGER
# This loads the .keras model into memory BEFORE the API starts accepting requests.
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[INFO] 🏥 Medical AI API is starting up...")
    try:
        load_ml_model()
        print("[INFO] ✅ Pneumonia Detection Model loaded successfully.")
    except Exception as e:
        print(f"[ERROR] ❌ Could not load model: {e}")
    yield
    print("[INFO] 🏥 API is shutting down...")

# 2. INITIALIZE FASTAPI
app = FastAPI(
    title="Pneumonia Detection API",
    description="A Deep Learning API for detecting Pneumonia in grayscale Chest X-Rays.",
    version="1.0.0",
    lifespan=lifespan
)

# 3. THE HEALTH CHECK
@app.get("/", tags=["Health"])
async def health_check():
    return {"status": "online", "model": "Pneumonia-CNN-v1"}

# 4. THE PREDICTION ENDPOINT
@app.post("/predict", tags=["Diagnostics"])
async def predict(file: UploadFile = File(...)):
    # Validate that the file is an image
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid X-Ray image.")

    try:
        # Read the raw bytes from the uploaded file
        image_bytes = await file.read()
        
        # Run our medical inference
        result = predict_image(image_bytes)
        
        return {
            "filename": file.filename,
            "prediction": result["class_name"],
            "confidence": f"{result['confidence'] * 100:.2f}%",
            "clinical_note": "This is an AI-assisted diagnostic. Please consult a radiologist."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference Error: {str(e)}")

# 5. RUNNER (Optional, allows running via 'python src/main.py')
if __name__ == "__main__":
    uvicorn.run("src.main:app", host="127.0.0.1", port=8000, reload=True)