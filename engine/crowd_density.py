
from ultralytics import YOLO
import cv2
import numpy as np
from .utils import get_logger, CROWD_DENSITY_THRESHOLDS, CROWD_LEVELS

logger = get_logger("CrowdDensity")

class CrowdDensityEstimator:
    def __init__(self, model_path='yolov8n.pt'): 
        self.model_path = model_path
        logger.info(f"Loading YOLO model: {self.model_path}")
        try:
            self.model = YOLO(self.model_path)
        except Exception as e:
            logger.warning(f"Could not load {self.model_path}, falling back to yolov8n.pt. Error: {e}")
            self.model = YOLO('yolov8n.pt')
        logger.info("YOLO model loaded.")

    def analyze_frame(self, frame):
        results = self.model(frame, classes=[0], verbose=False)
        
        count = 0
        total_person_area = 0
        height, width = frame.shape[:2]
        frame_area = height * width
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                count += 1
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                w = x2 - x1
                h = y2 - y1
                total_person_area += w * h
        
        density_score = total_person_area / frame_area if frame_area > 0 else 0
        
        if density_score > 0.35:
            level = "HIGH"
        elif density_score > 0.15 or count > 8:
            level = "MEDIUM"
        else:
            level = "LOW"
            
        return count, density_score, level

    def draw_results(self, frame, count, crowd_level):
        color = (0, 255, 0)
        if crowd_level == "MEDIUM":
            color = (0, 255, 255)
        elif crowd_level == "HIGH":
            color = (0, 0, 255)
            
        cv2.putText(frame, f"Crowd: {crowd_level} (Count: {count})", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        return frame
