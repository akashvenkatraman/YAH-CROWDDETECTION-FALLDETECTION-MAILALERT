
import time
from collections import deque
from .utils import get_logger

logger = get_logger("FallDetector")

class PersonTracker:
    def __init__(self, history_len=30):
        self.history = deque(maxlen=history_len)
        self.last_seen = time.time()
        self.still_since = None
        self.is_motionless = False

    def update(self, bbox, frame_h):
        # bbox: [x1, y1, x2, y2]
        x1, y1, x2, y2 = bbox
        center_y = (y1 + y2) / 2
        width = x2 - x1
        height = y2 - y1
        area = width * height
        
        self.history.append({
            "ts": time.time(),
            "center_y": center_y,
            "width": width,
            "height": height,
            "area": area,
            "y2": y2
        })
        self.last_seen = time.time()
        
        # Stillness check
        if len(self.history) >= 2:
            prev = self.history[-2]
            dist_moved = abs(center_y - prev["center_y"])
            if dist_moved < 5:
                if self.still_since is None:
                    self.still_since = time.time()
                elif (time.time() - self.still_since) > 3:
                    self.is_motionless = True
            else:
                self.still_since = None
                self.is_motionless = False

class FallDetector:
    def __init__(self, frame_h=416, frame_w=416):
        self.frame_h = frame_h
        self.frame_w = frame_w
        self.trackers = {} # track_id -> PersonTracker
        self.cooldown_secs = 300 # 5 minutes per patient
        self.alerts_last_sent = {} # track_id -> ts
        
        # Confidence settings
        self.min_confidence = 0.75

    def process_frame(self, detections):
        """
        detections: list of (track_id, [x1, y1, x2, y2])
        Returns: list of (track_id, event_type, confidence, severity)
        """
        active_ids = []
        events = []
        
        now = time.time()

        for track_id, bbox in detections:
            active_ids.append(track_id)
            if track_id not in self.trackers:
                self.trackers[track_id] = PersonTracker()
            
            tracker = self.trackers[track_id]
            tracker.update(bbox, self.frame_h)
            
            # Analyze for falls
            event = self._analyze_tracking(track_id, tracker)
            if event:
                events.append(event)

        # Cleanup old trackers
        to_delete = [tid for tid in self.trackers if tid not in active_ids and (now - self.trackers[tid].last_seen) > 5]
        for tid in to_delete:
            del self.trackers[tid]
            
        return events

    def _analyze_tracking(self, track_id, tracker):
        if len(tracker.history) < 5:
            return None
            
        history = list(tracker.history)
        latest = history[-1]
        
        triggers = 0
        total_checks = 3
        
        # A) Aspect ratio check (within 15 frames)
        # Person becomes horizontal (width > height)
        is_horizontal = False
        lookback_15 = history[-15:]
        for h in lookback_15:
            if h["width"] > h["height"]:
                is_horizontal = True
                break
        if is_horizontal: triggers += 1

        # B) Rapid Y-axis drop (40% of frame height within 5 frames)
        if len(history) >= 5:
            start_5 = history[-5]
            y_diff = latest["center_y"] - start_5["center_y"]
            if y_diff > (self.frame_h * 0.4):
                triggers += 1

        # C) Bounding box collapse (50% shrink within 10 frames)
        if len(history) >= 10:
            start_10 = history[-10]
            area_ratio = latest["area"] / start_10["area"] if start_10["area"] > 0 else 1.0
            if area_ratio < 0.5 and latest["y2"] > (self.frame_h * 0.7):
                triggers += 1

        confidence = triggers / total_checks
        
        if confidence >= self.min_confidence:
            # Check cooldown
            if (time.time() - self.alerts_last_sent.get(track_id, 0)) < self.cooldown_secs:
                return None
            
            severity = "medium"
            if tracker.is_motionless:
                severity = "high"
                # Check for critical (30s)
                if tracker.still_since and (time.time() - tracker.still_since) > 30:
                    severity = "critical"
            
            event_type = "fall"
            if tracker.is_motionless:
                event_type = "fall+impact"
                
            return {
                "track_id": track_id,
                "type": event_type,
                "confidence": confidence,
                "severity": severity,
                "stillness": time.time() - (tracker.still_since or time.time()) if tracker.is_motionless else 0
            }
            
        return None

    def mark_alert_sent(self, track_id):
        self.alerts_last_sent[track_id] = time.time()

    def get_posture(self, track_id):
        if track_id not in self.trackers: return "standing"
        tracker = self.trackers[track_id]
        if tracker.is_motionless: return "motionless"
        
        history = list(tracker.history)
        if len(history) < 5: return "standing"
        
        latest = history[-1]
        # Sitting/Couch check
        if 0.5 < (latest["width"] / latest["height"]) < 1.0 and latest["center_y"] > (self.frame_h * 0.6):
            return "sitting"
        
        # Fallen check (horizontal)
        if any(h["width"] > h["height"] for h in history[-10:]):
            return "fallen"
            
        # Movement check
        dist = abs(history[-1]["center_y"] - history[-5]["center_y"])
        if dist > 10: return "walking"
        
        return "standing"

    def is_approaching(self, track_id):
        """Returns True if the person is moving towards the user (down the frame)."""
        if track_id not in self.trackers: return False
        tracker = self.trackers[track_id]
        history = list(tracker.history)
        if len(history) < 10: return False
        
        # Check if Y coordinate is increasing (moving down)
        start_y = history[-10]["center_y"]
        end_y = history[-1]["center_y"]
        
        # Frame height is typically 416
        if (end_y - start_y) > (self.frame_h * 0.15):
            return True
        return False
