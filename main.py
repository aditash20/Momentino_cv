from typing import Annotated
from PIL import Image
import io

from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
import cv2

app = FastAPI()

open_vino_model = YOLO("/home/aditya-sharma/Desktop/momentino/yolov8n-oiv7_openvino_model")



@app.post("/detect_actors/")
async def detect_actors(file: UploadFile):
    contents = await file.read()

    image_stream = io.BytesIO(contents)
    image = Image.open(image_stream).convert("RGB")

    # run inference
    results = open_vino_model.predict(
        source=image,
        classes=[322, 594, 216, 63, 7, 160, 96]   # your selected classes
    )

    r = results[0]

    detections = []

    if r.boxes is not None:
        for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
            x1, y1, x2, y2 = box.tolist()
            class_id = int(cls)

            detections.append({
                "class_id": class_id,
                "class_name": r.names[class_id],
                "confidence": float(conf),
                "bbox": [x1, y1, x2, y2]
            })

    return {
        "filename": file.filename,
        "num_detections": len(detections),
        "detections": detections
    }