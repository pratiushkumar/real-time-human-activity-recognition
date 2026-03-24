import os
import torch
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
from src.model import CNNLSTMMultiTaskModel

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "model_lstm.pth")

model = CNNLSTMMultiTaskModel()
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

MAX_WINDOW_SIZE = 512

ACTIVITY_LABELS = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING"
]

POSTURE_LABELS = [
    "Dynamic",
    "Static"
]

class SensorInput(BaseModel):
    data: List[List[float]] = Field(
        ...,
        description="Sensor readings: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]",
        example=[
            [0.12, 0.21, 0.33, 0.01, 0.02, 0.03],
            [0.10, 0.19, 0.30, 0.02, 0.01, 0.04],
            [0.11, 0.20, 0.31, 0.02, 0.02, 0.03],
            [0.13, 0.22, 0.35, 0.01, 0.03, 0.02]
        ]
    )

class PredictionOutput(BaseModel):
    activity: str
    posture: str
    transition_probability: float

@app.get("/")
def home():
    return {"message": "HAR CNN + LSTM API running"}

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input: SensorInput):

    x = np.array(input.data)

    # Validate feature dimension
    if len(x.shape) != 2 or x.shape[1] != 6:
        raise HTTPException(
            status_code=400,
            detail="Each row must contain 6 sensor values: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]"
        )

    # Protect against extremely large payloads
    if x.shape[0] > MAX_WINDOW_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"Too many sensor readings. Maximum allowed is {MAX_WINDOW_SIZE}"
        )

    # Pad or truncate to 128 timesteps
    if x.shape[0] < 128:
        pad = np.zeros((128 - x.shape[0], 6))
        x = np.vstack((x, pad))
    elif x.shape[0] > 128:
        x = x[:128]

    try:
        x = torch.tensor(x).float()
        x = x.unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            act_out, pos_out, trans_out = model(x)

        activity = torch.argmax(act_out, dim=1).item()
        posture = torch.argmax(pos_out, dim=1).item()
        transition = torch.sigmoid(trans_out).item()

        return {
            "activity": ACTIVITY_LABELS[activity],
            "posture": POSTURE_LABELS[posture],
            "transition_probability": round(transition, 3)
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Inference error: {str(e)}"
        )