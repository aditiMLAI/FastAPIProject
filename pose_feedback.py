import logging

logger = logging.getLogger("YogaTrainerBackend")

class PoseFeedback:
    def __init__(self, pose_name: str):
        self.pose_name = pose_name
        self.feedback_service_url = f"http://127.0.0.1:8000/check_posture?pose_name={pose_name}"

    def get_feedback_url(self):
        """Return the feedback service URL for the specific pose."""
        return self.feedback_service_url

    def log_keypoint_visibility(self, keypoints):
        """Log visibility of key body parts for debugging."""
        left_shoulder = keypoints[11] if len(keypoints) > 11 else None
        right_shoulder = keypoints[12] if len(keypoints) > 12 else None
        if left_shoulder:
            logger.info(f"Left shoulder visibility: {left_shoulder.get('visibility', 0):.2f}")
        if right_shoulder:
            logger.info(f"Right shoulder visibility: {right_shoulder.get('visibility', 0):.2f}")

    def structure_feedback(self, feedback):
        structured_feedback = []

        # Define body parts for points and lines
        body_parts = {
            "head": {"point": "nose", "index": 0, "line": None},
            "nose": {"point": "nose", "index": 0, "line": None},
            "shoulder": {
                "point": ["left_shoulder", "right_shoulder"],
                "index": [11, 12],
                "line": ("left_shoulder", "right_shoulder")
            },
            "hip": {
                "point": ["left_hip", "right_hip"],
                "index": [23, 24],
                "line": ("left_hip", "right_hip")
            },
            "knee": {
                "point": ["left_knee", "right_knee"],
                "index": [25, 26],
                "line": ("left_knee", "right_knee")
            },
            "ankle": {
                "point": ["left_ankle", "right_ankle"],
                "index": [27, 28],
                "line": ("left_ankle", "right_ankle")
            },
            "foot": {
                "point": ["left_foot_index", "right_foot_index"],
                "index": [31, 32],
                "line": ("left_foot_index", "right_foot_index")
            },
            "wrist": {
                "point": ["left_wrist", "right_wrist"],
                "index": [15, 16],
                "line": ("left_wrist", "right_wrist")
            },
            "hand": {  # Often wrist and hand are combined, but including hand as point only
                "point": ["left_hand", "right_hand"],
                "index": [None, None],  # assuming no keypoint index for hand here
                "line": None
            }
        }

        for fb_msg in feedback:
            if isinstance(fb_msg, (list, tuple)):
                fb_msg_text = fb_msg[0].lower()
            else:
                fb_msg_text = fb_msg.lower()

            matched = False

            # Special cases for known phrases
            if "hip" in fb_msg_text and "tilt" in fb_msg_text:
                structured_feedback.append({
                    "type": "line",
                    "message": fb_msg,
                    "from_part": "left_hip",
                    "to_part": "right_hip",
                })
                matched = True
            elif "lifted knee too bent" in fb_msg_text:
                structured_feedback.append({
                    "type": "line",
                    "message": fb_msg,
                    "from_part": "left_knee",
                    "to_part": "left_ankle",
                })
                matched = True
            elif "foot placement too low" in fb_msg_text:
                structured_feedback.append({
                    "type": "line",
                    "message": fb_msg,
                    "from_part": "left_foot_index",
                    "to_part": "left_ankle",
                })
                matched = True

            # Iterate all body parts keywords
            for keyword, parts in body_parts.items():
                if keyword in fb_msg_text:
                    # Add points for left and right (or single if not list)
                    if isinstance(parts["point"], list):
                        # Add line if available
                        if parts["line"]:
                            structured_feedback.append({
                                "type": "line",
                                "message": fb_msg,
                                "from_part": parts["line"][0],
                                "to_part": parts["line"][1],
                            })

                        for i, point in enumerate(parts["point"]):
                            structured_feedback.append({
                                "type": "point",
                                "body_part": point,
                                "message": fb_msg,
                                "keypoint_index": parts["index"][i],
                            })
                    else:
                        # Single point body part with no line
                        structured_feedback.append({
                            "type": "point",
                            "body_part": parts["point"],
                            "message": fb_msg,
                            "keypoint_index": parts["index"],
                        })
                    matched = True
                    break

            # Pose-specific feedback
            if not matched and self.pose_name == "tree_pose" and "balance" in fb_msg_text:
                structured_feedback.append({
                    "type": "point",
                    "body_part": "foot",
                    "message": fb_msg,
                    "keypoint_index": None
                })
                matched = True
            elif not matched and self.pose_name == "warrior_pose" and "knee" in fb_msg_text:
                structured_feedback.append({
                    "type": "point",
                    "body_part": "knee",
                    "message": fb_msg,
                    "keypoint_index": None
                })
                matched = True

            if not matched:
                structured_feedback.append({
                    "type": "general",
                    "body_part": None,
                    "message": fb_msg,
                    "keypoint_index": None
                })

        return structured_feedback
