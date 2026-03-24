# Real-Time Human Activity Recognition using CNN–LSTM

This project implements an **end‑to‑end Human Activity Recognition (HAR) system** using smartphone inertial sensor data.  
The system trains deep learning models to classify **human activities, posture state, and activity transitions** from accelerometer and gyroscope signals.

The trained model is exposed through a **FastAPI inference API** and containerized using **Docker**, making the system ready for deployment as a machine‑learning service.

---

# Project Highlights

- Human Activity Recognition from smartphone sensors
- Multi‑task learning for **activity, posture, and transition detection**
- Temporal modeling using **CNN + LSTM architecture**
- Subject‑independent evaluation
- **FastAPI inference API** for model serving
- Interactive **Swagger documentation** for testing
- **Dockerized deployment‑ready ML service**

---

# Dataset

**UCI HAR Dataset**

- 30 subjects
- 6 activities
- Accelerometer + gyroscope signals
- Sampling frequency: **50 Hz**
- Window size: **2.56 seconds (128 samples)**

Dataset link:

https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones

Dataset is **not included in this repository**.

---

# Activities Detected

The system predicts the following activities:

```
WALKING
WALKING_UPSTAIRS
WALKING_DOWNSTAIRS
SITTING
STANDING
LAYING
```

The system also predicts:

```
Posture: Static / Dynamic
Transition: Probability of activity change
```

---

# Model Architecture

## CNN Multi‑Task Baseline

- Shared **CNN feature extractor**
- Three prediction heads:

```
Activity classification (6 classes)
Posture classification (static vs dynamic)
Transition detection (binary)
```

---

## CNN + LSTM Extension

The baseline CNN model is extended with an **LSTM layer** to capture temporal relationships between consecutive sensor windows.

Pipeline:

```
Sensor Window (128x6)
        ↓
CNN Feature Extractor
        ↓
Temporal Sequence
        ↓
LSTM
        ↓
Task Heads
```

Benefits:

- Models temporal motion patterns
- Improves transition detection
- Captures sequential dependencies

---

# Results

| Model | Activity Accuracy | Posture Accuracy | Transition F1 |
|------|------------------|------------------|---------------|
| CNN | 82.7% | 100% | 0.19 |
| CNN (loss weighted) | 83.8% | 99.9% | 0.16 |
| **CNN + LSTM** | **84.2%** | **99.9%** | **0.88** |

Key Insight:

```
Transition detection requires temporal context.
CNN alone struggles with transitions,
but adding LSTM dramatically improves performance.
```

---

# System Architecture

```
Client
   │
   ▼
POST /predict
   │
   ▼
FastAPI Inference API
   │
   ▼
CNN + LSTM Model
   │
   ▼
Prediction JSON
```

The API validates input, preprocesses sensor data, performs inference, and returns structured predictions.

---

# API Endpoints

| Endpoint | Method | Description |
|--------|--------|-------------|
| `/` | GET | API status message |
| `/health` | GET | Health check endpoint |
| `/predict` | POST | Run activity recognition |
| `/docs` | GET | Swagger API documentation |

---

# API Request Example

Endpoint:

```
POST /predict
```

Request Body:

```json
{
  "data": [
    [0.12,0.21,0.33,0.01,0.02,0.03],
    [0.10,0.19,0.30,0.02,0.01,0.04]
  ]
}
```

Each row represents:

```
[acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]
```

---

# API Response Example

```json
{
  "activity": "WALKING",
  "posture": "Dynamic",
  "transition_probability": 0.21
}
```

---

# Running the API Locally

Start the FastAPI server:

```
uvicorn api.main:app --reload
```

Open Swagger documentation:

```
http://127.0.0.1:8000/docs
```

---

# Docker Deployment

Build the Docker image:

```
docker build -t har-api .
```

Run the container:

```
docker run -p 8000:8000 har-api
```

Access API documentation:

```
http://localhost:8000/docs
```

---

# Technologies Used

- Python
- PyTorch
- FastAPI
- Pydantic
- NumPy
- Docker

---

# Future Improvements

- Real-time sensor streaming from mobile devices
- Model optimization using ONNX
- Kubernetes deployment
- Edge deployment for wearable devices

---

# Author

Anshul Singh

AI / Machine Learning Engineer
