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
from pose_feedback import PoseFeedback
from fastapi import Query
import asyncio

router = APIRouter()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("YogaTrainerBackend")

OPENPOSE_PROTO = "models/pose/coco/pose_deploy_linevec.prototxt"
OPENPOSE_WEIGHTS = "models/pose/coco/pose_iter_440000.caffemodel"

debug = False  # Set True to enable mock response
feedback_log_sequence = 0

mp_pose = mp.solutions.pose
POSE_CONNECTIONS = mp_pose.POSE_CONNECTIONS
KEYPOINT_HISTORY_LENGTH = 5
keypoint_history = deque(maxlen=KEYPOINT_HISTORY_LENGTH)
last_feedback = None
feedback_counter = 0
FEEDBACK_THRESHOLD = 3
POSES_WITH_HANDS = {"namaste_pose", "prayer_pose", "some_other_pose"}

mp_hands = mp.solutions.hands


async def get_hand_keypoints(image: Image.Image):
    img_rgb = np.array(image.convert("RGB"))
    with mp_hands.Hands(static_image_mode=True, max_num_hands=2) as hands_detector:
        results = hands_detector.process(img_rgb)

    left_hand = []
    right_hand = []

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            hand_keypoints = []
            for lm in hand_landmarks.landmark:
                hand_keypoints.append({
                    "x": lm.x,
                    "y": lm.y,
                    "z": lm.z,
                    "visibility": 1.0,  # Hands don't have visibility score in mediapipe, set to 1 or ignore
                    "correct": True,
                })

            if handedness.classification[0].label == "Left":
                left_hand = hand_keypoints
            else:
                right_hand = hand_keypoints

    return left_hand, right_hand


def smooth_keypoints(keypoints_list):
    if not keypoints_list:
        return []
    stacked = np.array([[(kp["x"], kp["y"]) for kp in frame] for frame in keypoints_list])
    median_points = np.median(stacked, axis=0)
    smoothed = []
    for i, kp in enumerate(keypoints_list[-1]):
        smoothed.append({
            **kp,
            "x": float(median_points[i][0]),
            "y": float(median_points[i][1]),
        })
    return smoothed


# Global net loaded once, same as before
net = cv2.dnn.readNetFromCaffe(OPENPOSE_PROTO, OPENPOSE_WEIGHTS)

# Mapping OpenPose COCO (18 points) indices to MediaPipe 33-point indices (approximate)
OPENPOSE_TO_MEDIAPIPE_INDEX_MAP = {
    0: 0,    # Nose
    1: 11,   # Left Shoulder
    2: 13,   # Left Elbow
    3: 15,   # Left Wrist
    4: 12,   # Right Shoulder
    5: 14,   # Right Elbow
    6: 16,   # Right Wrist
    7: 23,   # Left Hip
    8: 25,   # Left Knee
    9: 27,   # Left Ankle
    10:24,   # Right Hip
    11:26,   # Right Knee
    12:28,   # Right Ankle
    14:1,    # Left Eye
    15:4,    # Right Eye
    16:2,    # Left Ear
    17:5,    # Right Ear
}

async def getopencv_keypoints(image: Image.Image):
    # Convert PIL image to OpenCV BGR
    image_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    height, width = image_bgr.shape[:2]

    def run_openpose():
        in_width, in_height = 368, 368
        inp_blob = cv2.dnn.blobFromImage(image_bgr, 1.0 / 255, (in_width, in_height),
                                         (0, 0, 0), swapRB=False, crop=False)
        net.setInput(inp_blob)
        output = net.forward()
        return output

    # Run blocking OpenCV DNN in threadpool to keep async
    output = await asyncio.to_thread(run_openpose)

    H, W = output.shape[2], output.shape[3]

    # Initialize full MediaPipe-style 33 keypoints with defaults
    mp_keypoints = [{
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "visibility": 0.0,
        "correct": False,
    } for _ in range(33)]

    threshold = 0.1
    for op_idx, mp_idx in OPENPOSE_TO_MEDIAPIPE_INDEX_MAP.items():
        prob_map = output[0, op_idx, :, :]
        min_val, prob, min_loc, point = cv2.minMaxLoc(prob_map)

        if prob > threshold:
            x = (width * point[0]) / W
            y = (height * point[1]) / H
            mp_keypoints[mp_idx] = {
                "x": x / width,
                "y": y / height,
                "z": 0.0,
                "visibility": float(prob),
                "correct": True,
            }

    return {
        "landmarks": mp_keypoints,
        "image_bgr": image_bgr,
        "crop_coords": (0, 0, width, height),
        "image_height": height,
    }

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
async def process_image(pose_name: str = Query(...),
                        file: UploadFile = File(...)):
    global last_feedback, feedback_counter, feedback_log_sequence

    if not pose_name:
        raise HTTPException(status_code=400, detail="pose_name is required")

    start_time = time.time()
    logger.info(f"Received image file: {file.filename} for pose: {pose_name}")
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

    # Get body keypoints
    result = await get_keypoints(image)
   # result = await getopencv_keypoints(image)
    raw_keypoints = result["landmarks"]
    image_bgr = result["image_bgr"]
    x1, y1, x2, y2 = result.get("crop_coords", (0, 0, image.width, image.height))
    image_height = result["image_height"]
    image_width = x2 - x1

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

    # Conditional hand keypoints extraction
    left_hand_landmarks = []
    right_hand_landmarks = []
    if pose_name.lower() in POSES_WITH_HANDS:
        left_hand_landmarks, right_hand_landmarks = await get_hand_keypoints(image)

    # Compose input for feedback, include hands if available

    pose_input = {
        "landmarks": smoothed_keypoints,
        "image_height": image_height,
        "image_width": image_width,
    }

    if left_hand_landmarks:
        pose_input["left_hand_landmarks"] = left_hand_landmarks
    if right_hand_landmarks:
        pose_input["right_hand_landmarks"] = right_hand_landmarks

    # Pose feedback handler
    feedback_handler = PoseFeedback(pose_name)

    async with httpx.AsyncClient() as client:
        try:
            feedback_url = feedback_handler.get_feedback_url()
            response = await client.post(feedback_url, json=pose_input)
            response.raise_for_status()
        except Exception as e:
            logger.error(f"Error contacting feedback service: {e}")
            raise HTTPException(status_code=500, detail="Feedback service error")

        feedback_resp = response.json()
        current_feedback = feedback_resp.get("feedback", [])
        keypoints_with_correctness = feedback_resp.get("keypoints", [])
        score = feedback_resp.get("score", 0.0)
        feedback_handler.log_keypoint_visibility(keypoints_with_correctness)

    if current_feedback == last_feedback:
        feedback_counter = 0
    else:
        feedback_counter += 1

    if feedback_counter >= FEEDBACK_THRESHOLD:
        last_feedback = current_feedback
        feedback_counter = 0

    feedback_to_send = last_feedback if last_feedback else current_feedback

    structured_feedback = feedback_handler.structure_feedback(feedback_to_send)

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

    # Determine status
    pose_status = get_pose_status(score)

    return {
        "image_base64": encoded_img,
        "feedback": structured_feedback,
        "keypoints": keypoints_with_correctness,
        "score": score,
        "status": pose_status
    }
def get_pose_status(score: float) -> str:
    if score < 50:
        return "Needs Improvement - Align your body to start the pose."
    elif score < 85:
        return "Doing - Keep going."
    elif score < 95:
        return "Almost Perfect - Minor adjustments."
    else:
        return "Perfect - Great job!"
