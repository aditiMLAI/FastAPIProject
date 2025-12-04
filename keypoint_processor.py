
from pydantic import BaseModel
from typing import List
import numpy as np

class Keypoint(BaseModel):
    x: float
    y: float
    visibility: float


class PoseInput(BaseModel):
    landmarks: List[Keypoint]
    image_height: int