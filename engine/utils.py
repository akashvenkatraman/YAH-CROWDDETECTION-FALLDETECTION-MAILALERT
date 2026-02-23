
import logging
import os
import cv2

# setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)

def get_logger(name):
    return logging.getLogger(name)

# Constants
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CONFIDENCE_THRESHOLD = 0.5
CROWD_DENSITY_THRESHOLDS = {
    'LOW': 0.1,   # 10% coverage
    'MEDIUM': 0.3 # 30% coverage
}
# Crowd noise levels mappings
CROWD_LEVELS = ["LOW", "MEDIUM", "HIGH"]

def resize_frame(frame, width=FRAME_WIDTH, height=FRAME_HEIGHT):
    return cv2.resize(frame, (width, height))
