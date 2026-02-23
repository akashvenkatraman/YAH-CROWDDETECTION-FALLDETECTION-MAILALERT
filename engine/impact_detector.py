
import cv2
import numpy as np
from collections import deque
from .utils import get_logger

logger = get_logger("ImpactDetector")

class ImpactDetector:
    def __init__(self,
                 spike_multiplier: float = 12.0,
                 baseline_window:  int   = 30,
                 min_baseline:     float = 3.0,
                 cooldown_secs:    float = 10.0):
        self.spike_multiplier = spike_multiplier
        self.min_baseline     = min_baseline
        self.cooldown_secs    = cooldown_secs

        self._baseline_buf = deque(maxlen=baseline_window)
        self._prev_gray    = None
        self._last_trigger = 0.0

        # Public: set this to receive alerts
        self.on_impact = None   # callback(label: str)

    def update(self, frame) -> bool:
        import time
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None:
            self._prev_gray = gray
            return False

        # Dense optical flow
        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray,
            None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        self._prev_gray = gray

        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        motion  = float(np.mean(mag))

        self._baseline_buf.append(motion)
        baseline = float(np.mean(self._baseline_buf))

        now = time.time()
        if (baseline > self.min_baseline and
                motion > baseline * self.spike_multiplier and
                (now - self._last_trigger) > self.cooldown_secs):

            self._last_trigger = now
            label = f"Physical impact detected (motion {motion:.1f}× baseline {baseline:.1f})"
            logger.warning(label)
            if self.on_impact: self.on_impact(label)
            return True

        return False

    def check_velocity(self, track_id, center_x, center_y):
        """Step 3A: Sudden velocity spike (>120px shift)"""
        if not hasattr(self, "_prev_centers"): self._prev_centers = {}
        
        now = time.time()
        if track_id in self._prev_centers:
            prev_x, prev_y, prev_ts = self._prev_centers[track_id]
            dist = ((center_x - prev_x)**2 + (center_y - prev_y)**2)**0.5
            
            if dist > 120 and (now - self._last_trigger) > self.cooldown_secs:
                self._last_trigger = now
                label = f"Impact: High velocity movement ({int(dist)}px spike)"
                logger.warning(label)
                if self.on_impact: self.on_impact(label)
                return True
        
        self._prev_centers[track_id] = (center_x, center_y, now)
        return False

    def reset(self):
        self._baseline_buf.clear()
        self._prev_gray = None
