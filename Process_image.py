from fastapi import APIRouter, File, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageDraw
import numpy as np
from io import BytesIO
from starlette.responses import JSONResponse
from ultralytics import YOLO
from MediaPipe_ProcessImage import get_keypoints

router = APIRouter()
@router.post("/extract_keypoints/")
async def extract_keypoints(file: UploadFile = File(...)):
    # Read image data from the uploaded file
    image_data = await file.read()
    image = Image.open(BytesIO(image_data))

    # Extract keypoints and annotated image
    result = get_keypoints(image)
    keypoints = result["landmarks"]
    print(keypoints)
    image_height = result["image_height"]
    pose_input = {
        "landmarks": keypoints,
        "image_height": image_height
    }


    return JSONResponse(content={"pose_input": pose_input})