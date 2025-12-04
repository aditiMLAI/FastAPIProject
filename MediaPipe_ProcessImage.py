import logging
from fastapi import APIRouter, File, UploadFile, HTTPException
import cv2
import mediapipe as mp
import numpy as np
from io import BytesIO
from PIL import Image
import httpx
import base64
import time
from collections import deque

router = APIRouter()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("YogaTrainerBackend")

debug = False  # Set True to enable mock response
feedback_log_sequence = 0

mp_pose = mp.solutions.pose
POSE_CONNECTIONS = mp_pose.POSE_CONNECTIONS
FEEDBACK_SERVICE_URL = "http://127.0.0.1:8000/check_posture?pose_name=mountain_pose"

KEYPOINT_HISTORY_LENGTH = 5
keypoint_history = deque(maxlen=KEYPOINT_HISTORY_LENGTH)
last_feedback = None
feedback_counter = 0
FEEDBACK_THRESHOLD = 3

def smooth_keypoints(keypoints_list):
    if not keypoints_list:
        return []
    stacked = np.array([[ (kp["x"], kp["y"]) for kp in frame] for frame in keypoints_list])
    median_points = np.median(stacked, axis=0)
    smoothed = []
    for i, kp in enumerate(keypoints_list[-1]):
        smoothed.append({
            **kp,
            "x": float(median_points[i][0]),
            "y": float(median_points[i][1]),
        })
    return smoothed

def check_shoulder_visibility(keypoints):
    left_shoulder = keypoints[11] if len(keypoints) > 11 else None
    right_shoulder = keypoints[12] if len(keypoints) > 12 else None
    if left_shoulder:
        logger.info(f"Left shoulder visibility: {left_shoulder.get('visibility', 0):.2f}")
    if right_shoulder:
        logger.info(f"Right shoulder visibility: {right_shoulder.get('visibility', 0):.2f}")

async def get_keypoints(image: Image.Image):
    img_rgb = np.array(image.convert("RGB"))
    with mp_pose.Pose(static_image_mode=True) as pose_detector:
        results = pose_detector.process(img_rgb)

    if not results.pose_landmarks:
        logger.info("No pose landmarks detected.")
        return {
            "landmarks": [],
            "image_bgr": img_rgb[:, :, ::-1].copy(),
            "crop_coords": (0, 0, image.width, image.height),
            "image_height": image.height,
        }

    keypoints = []
    for lm in results.pose_landmarks.landmark:
        keypoints.append({
            "x": lm.x,
            "y": lm.y,
            "z": lm.z,
            "visibility": lm.visibility,
            "correct": True,
        })

    return {
        "landmarks": keypoints,
        "image_bgr": img_rgb[:, :, ::-1].copy(),
        "crop_coords": (0, 0, image.width, image.height),
        "image_height": image.height,
    }

@router.post("/process_image/")
async def process_image(file: UploadFile = File(...)):
    global last_feedback, feedback_counter, feedback_log_sequence

    start_time = time.time()
    logger.info(f"Received image file: {file.filename}")
    if debug:
        return {
            "image_base64": None,
            "feedback": [{
                "body_part": "left_shoulder",
                "message": "Test OK: static debug response",
                "keypoint_index": 11
            }],
            "keypoints": [],
        }

    image_data = await file.read()
    try:
        image = Image.open(BytesIO(image_data))
    except Exception as e:
        raise HTTPException(status_code=400, detail="Invalid image file")

    result = await get_keypoints(image)
    raw_keypoints = result["landmarks"]
    image_bgr = result["image_bgr"]
    x1, y1, x2, y2 = result.get("crop_coords", (0, 0, image.width, image.height))
    image_height = result["image_height"]

    if len(raw_keypoints) == 0:
        return {
            "image_base64": None,
            "feedback": [{
                "body_part": None,
                "message": "Keypoints not detected. Please ensure full body is visible.",
                "keypoint_index": None
            }],
            "keypoints": [],
        }

    keypoint_history.append(raw_keypoints)

    if len(keypoint_history) < KEYPOINT_HISTORY_LENGTH:
        smoothed_keypoints = raw_keypoints
    else:
        smoothed_keypoints = smooth_keypoints(list(keypoint_history))

    pose_input = {
        "landmarks": smoothed_keypoints,
        "image_height": image_height,
    }

    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(FEEDBACK_SERVICE_URL, json=pose_input)
            response.raise_for_status()
        except Exception as e:
            logger.error(f"Error contacting feedback service: {e}")
            raise HTTPException(status_code=500, detail="Feedback service error")

        feedback_resp = response.json()
        current_feedback = feedback_resp.get("feedback", [])
        keypoints_with_correctness = feedback_resp.get("keypoints", [])
        check_shoulder_visibility(keypoints_with_correctness)

    if current_feedback == last_feedback:
        feedback_counter = 0
    else:
        feedback_counter += 1

    if feedback_counter >= FEEDBACK_THRESHOLD:
        last_feedback = current_feedback
        feedback_counter = 0

    feedback_to_send = last_feedback if last_feedback else current_feedback

    structured_feedback = []
    for fb_msg in feedback_to_send:
        fb_msg_lower = fb_msg.lower()

        if "shoulder" in fb_msg_lower and "align" in fb_msg_lower:
            structured_feedback.append({
                "message": fb_msg,
                "from_part": "left_shoulder",
                "to_part": "right_shoulder",
            })
        elif "hip" in fb_msg_lower and "tilt" in fb_msg_lower:
            structured_feedback.append({
                "message": fb_msg,
                "from_part": "left_hip",
                "to_part": "right_hip",
            })
        elif "shoulder" in fb_msg_lower:
            if "left" in fb_msg_lower:
                structured_feedback.append({
                    "body_part": "left_shoulder",
                    "message": fb_msg,
                    "keypoint_index": 11
                })
            elif "right" in fb_msg_lower:
                structured_feedback.append({
                    "body_part": "right_shoulder",
                    "message": fb_msg,
                    "keypoint_index": 12
                })
            else:
                structured_feedback.append({
                    "body_part": "shoulder",
                    "message": fb_msg,
                    "keypoint_index": None
                })
        elif "feet" in fb_msg_lower or "foot" in fb_msg_lower:
            structured_feedback.append({
                "body_part": "ankle",
                "message": fb_msg,
                "keypoint_index": None
            })
        elif "hip" in fb_msg_lower:
            structured_feedback.append({
                "body_part": "hip",
                "message": fb_msg,
                "keypoint_index": None
            })
        elif "head" in fb_msg_lower or "nose" in fb_msg_lower:
            structured_feedback.append({
                "body_part": "nose",
                "message": fb_msg,
                "keypoint_index": 0
            })
        else:
            structured_feedback.append({
                "body_part": None,
                "message": fb_msg,
                "keypoint_index": None
            })

    h, w, _ = image_bgr.shape

    def kp_to_pixel(kp):
        return int(kp['x'] * (x2 - x1)) + x1, int(kp['y'] * (y2 - y1)) + y1

    kp_dict = {i: kp for i, kp in enumerate(keypoints_with_correctness)}

    for connection in POSE_CONNECTIONS:
        start_idx, end_idx = connection
        if start_idx not in kp_dict or end_idx not in kp_dict:
            continue
        start_kp = kp_dict[start_idx]
        end_kp = kp_dict[end_idx]
        if not start_kp.get("correct", True) or not end_kp.get("correct", True):
            start_pt = kp_to_pixel(start_kp)
            end_pt = kp_to_pixel(end_kp)
            cv2.line(image_bgr, start_pt, end_pt, (0, 0, 255), 4)

    for i, kp in kp_dict.items():
        if not kp.get("correct", True):
            cx, cy = kp_to_pixel(kp)
            cv2.circle(image_bgr, (cx, cy), 6, (0, 0, 255), -1)

    processed_image = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    img_byte_arr = BytesIO()
    processed_image.save(img_byte_arr, format='JPEG')
    encoded_img = base64.b64encode(img_byte_arr.getvalue()).decode("utf-8")

    feedback_log_sequence += 1
    logger.info(f"Processed feedback log #{feedback_log_sequence}")
    logger.info(f"Processing time: {(time.time() - start_time):.2f}s")

    return {
        "image_base64": encoded_img,
        "feedback": structured_feedback,
        "keypoints": keypoints_with_correctness,
    }
