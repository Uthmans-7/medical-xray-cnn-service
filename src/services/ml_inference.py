import tensorflow as tf
import numpy as np
from PIL import Image
import io

# Global variable to hold the brain
model = None
# Define our new medical classes
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

def load_ml_model():
    global model
    model_path = "ml_models/pneumonia_cnn.keras"
    model = tf.keras.models.load_model(model_path)
    print(f"🏥 Medical Model loaded from {model_path}")

def predict_image(image_bytes: bytes):
    # 1. Open the image and convert to GRAYSCALE ('L')
    img = Image.open(io.BytesIO(image_bytes)).convert('L')
    
    # 2. Resize to the exact size the model was trained on (150x150)
    img = img.resize((150, 150))
    
    # 3. Convert to Array and Normalize (0 to 1)
    img_array = np.array(img) / 255.0
    
    # 4. Reshape for the CNN: (Batch, Height, Width, Channels)
    # Since it's grayscale, channels = 1
    img_array = img_array.reshape(1, 150, 150, 1)

    # 5. Run Inference
    prediction = model.predict(img_array)
    
    # Since we used a 'sigmoid' activation, the result is a probability
    # 0 = Normal, 1 = Pneumonia
    confidence = float(prediction[0][0])
    
    # Threshold at 0.5
    if confidence > 0.85:
        class_name = CLASS_NAMES[1]
        display_confidence = confidence
    else:
        class_name = CLASS_NAMES[0]
        display_confidence = 1 - confidence

    return {
        "class_name": class_name,
        "confidence": display_confidence
    }