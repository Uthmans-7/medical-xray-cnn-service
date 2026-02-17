import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def get_data_generators(batch_size=32, target_size=(150, 150)):
    # 1. Training Generator with a 20% validation split
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1,
        validation_split=0.2  # <--- The Fix: Create a real validation set
    )

    # 2. Test Generator (No split needed here)
    test_datagen = ImageDataGenerator(rescale=1./255)

    # Path to your raw data
    train_path = "data/raw/chest_xray/train"
    test_path = "data/raw/chest_xray/test"

    # Training Set (80% of train folder)
    train_gen = train_datagen.flow_from_directory(
        train_path,
        target_size=target_size,
        batch_size=batch_size,
        color_mode='grayscale', # Keeping it grayscale as requested
        class_mode='binary',
        subset='training'       # <--- Pulls the 80%
    )

    # Validation Set (20% of train folder)
    val_gen = train_datagen.flow_from_directory(
        train_path,
        target_size=target_size,
        batch_size=batch_size,
        color_mode='grayscale',
        class_mode='binary',
        subset='validation'     # <--- Pulls the 20%
    )

    # Final Test Set (The 'blind' exam)
    test_gen = test_datagen.flow_from_directory(
        test_path,
        target_size=target_size,
        batch_size=batch_size,
        color_mode='grayscale',
        class_mode='binary'
    )

    return train_gen, val_gen, test_gen