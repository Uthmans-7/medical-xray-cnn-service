import os
import zipfile
from pathlib import Path

# 1. Point to your kaggle.json for authentication
os.environ['KAGGLE_CONFIG_DIR'] = "."

def setup_medical_data():
    # Define paths using Pathlib for professional path handling
    raw_data_path = Path("data/raw")
    raw_data_path.mkdir(parents=True, exist_ok=True)

    print("[INFO] Downloading Chest X-Ray dataset...")
    # This command pulls the specific pneumonia dataset
    os.system('kaggle datasets download -d paultimothymooney/chest-xray-pneumonia')

    print("[INFO] Extracting raw images...")
    with zipfile.ZipFile('chest-xray-pneumonia.zip', 'r') as zip_ref:
        # We extract into data/raw/
        zip_ref.extractall(raw_data_path)

    # Cleanup the downloaded zip file to keep the root clean
    if os.path.exists('chest-xray-pneumonia.zip'):
        os.remove('chest-xray-pneumonia.zip')
    
    print(f"✅ SUCCESS: Raw data is now located in {raw_data_path}")

if __name__ == "__main__":
    setup_medical_data()