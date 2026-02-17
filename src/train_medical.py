import os
import tensorflow as tf
from sklearn.utils import class_weight
import numpy as np
from src.services.preprocess import get_data_generators
from src.models.medical_cnn import build_medical_cnn

def train_model():
    print("------------------------------------------------")
    print("🏥 STARTING MEDICAL AI TRAINING (X-RAY)")
    print("------------------------------------------------")

    # 1. Initialize our Preprocessing Generators
    # We use 150x150 for faster training while keeping detail
    train_gen, val_gen, test_gen = get_data_generators(batch_size=32, target_size=(150, 150))

    # 2. HANDLE CLASS IMBALANCE (The "Pro" Move)
    # We tell the AI to care 3x more when it sees a "Normal" lung
    labels = train_gen.classes
    weights = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(labels),
        y=labels
    )
    class_weights = dict(enumerate(weights))
    print(f"[INFO] Applied Class Weights: {class_weights}")

    # 3. Build the Grayscale CNN
    model = build_medical_cnn(input_shape=(150, 150, 1))

    # 4. Add Early Stopping
    # Stop if the model stops improving to save electricity/time
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=3, restore_best_weights=True
    )

    # 5. Training Loop
    print("[INFO] Commencing training...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=10, # Start with 10; the early stop will handle the rest
        class_weight=class_weights,
        callbacks=[early_stop]
    )

    # 6. Final Evaluation
    print("\n[INFO] Evaluating on unseen test data...")
    test_loss, test_acc = model.evaluate(test_gen)
    print(f"✅ Final Test Accuracy: {test_acc*100:.2f}%")

    # 7. Save the Medical Brain
    os.makedirs("ml_models", exist_ok=True)
    model.save("ml_models/pneumonia_cnn.keras")
    print("✅ SUCCESS: Model saved to ml_models/pneumonia_cnn.keras")

if __name__ == "__main__":
    train_model()