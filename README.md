

---

#  Chest X-Ray Pneumonia Detection System

A diagnostic AI service that uses a custom-built Convolutional Neural Network (CNN) and FastAPI to identify Pneumonia in grayscale medical images. This project demonstrates a complete data pipeline from raw image acquisition to real-time API inference.

##  Key Features

* **Medical-Grade Preprocessing**: Uses 1-channel grayscale conversion to focus on lung density and reduce noise.
* **Class Imbalance Handling**: Implements scikit-learn class weights to ensure fair detection between Normal and Pneumonia cases.
* **High-Performance API**: Built with FastAPI using a Lifespan Context Manager to load the model into memory once for fast predictions.
* **Custom CNN Architecture**: A deep architecture with BatchNormalization and Dropout layers to prevent overfitting on medical noise.

---

##  Project Structure

```text
medical_ai_project/
├── data/                # (Ignored by Git) Raw and processed X-Rays
├── src/                 
│   ├── api/             # FastAPI routers
│   ├── models/          # CNN architecture (medical_cnn.py)
│   ├── services/        # Preprocessing & Inference logic
│   └── train_medical.py # Training engine with class weighting
├── ml_models/           # Saved .keras model files
├── .gitignore           # Prevents uploading 2.3GB of data
└── requirements.txt     # Project dependencies

```

---

##  Setup & Installation

### 1. Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

```

### 2. Data Acquisition

This project uses the **Chest X-Ray Images (Pneumonia)** dataset. To download the 2.3GB raw data, use the provided script (requires a `kaggle.json` key):

```powershell
python -m src.download_data

```

### 3. Training the Model

To train the CNN from scratch on the raw dataset:

```powershell
python -m src.train_medical

```

---

##  API Usage

Start the server using Uvicorn:

```powershell
python -m uvicorn src.main:app --reload

```

Once running, access the **Interactive API Documentation** at: `http://127.0.0.1:8000/docs`

### Example Endpoint: `/predict`

* **Method**: `POST`
* **Input**: `.jpeg` or `.png` Chest X-Ray
* **Output**: JSON containing the diagnosis and confidence score.

---

##  Technical Implementation Details

* **Input Shape**: 150x150x1 (Grayscale)
* **Loss Function**: Binary Cross-Entropy
* **Optimizer**: Adam
* **Thresholding**: Custom decision threshold set to **0.85** to optimize precision for healthy (Normal) lung detection.

---

