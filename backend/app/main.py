# backend/app/main.py
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import cv2
from .model import ONNXYolo
import os
from typing import List

# label map: adjust to your classes in same order as training
LABELS = [
    'অ','আ','ই','উ','এ',
    'ও','ক','খ','গ','ঘ','চ',
    'ছ','জ','ঝ',
    'ট','ঠ','ড','ঢ',
    'ত','থ','ন',
    'প','ফ','ব','ভ','ম',
    'য়','র','ল','স','হ','ড়',
    'ং','ঃ','joint','space','stop','দ','ধ'
]

# MODEL_PATH = os.environ.get("MODEL_PATH", "/app/best.onnx")
MODEL_PATH = os.environ.get("MODEL_PATH", "best.onnx")
print(os.path.exists(MODEL_PATH))
INPUT_SIZE = int(os.environ.get("INPUT_SIZE", "320"))
CONF = float(os.environ.get("CONF", "0.35"))
IOU = float(os.environ.get("IOU", "0.45"))

app = FastAPI(title="Sign Detection ONNX API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten origin in production
    allow_methods=["*"],
    allow_headers=["*"],
)

yolo = ONNXYolo(MODEL_PATH, input_size=INPUT_SIZE, conf_thres=CONF, iou_thres=IOU)

@app.get("/")
def health():
    return {"status":"ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    nparr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse({"error": "could not decode image"}, status_code=400)
    preds = yolo.predict(img)
    # map class ids to labels
    for p in preds:
        p["label"] = LABELS[p["class"]] if p["class"] < len(LABELS) else str(p["class"])
    return {"predictions": preds}
