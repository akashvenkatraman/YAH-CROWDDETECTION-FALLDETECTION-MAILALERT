
import cv2
import time
import os
import threading
from collections import deque
from .utils import get_logger

logger = get_logger("IncidentRecorder")

class IncidentRecorder:
    def __init__(self, pre_seconds=20, post_seconds=10, fps=15, size=(640, 480)):
        self.pre_seconds  = pre_seconds
        self.post_seconds = post_seconds
        self.fps          = fps
        self.size         = size

        buf_len = int(pre_seconds * fps)
        self._buffer = deque(maxlen=buf_len)

        self._recording    = False
        self._post_frames  = []
        self._post_needed  = int(post_seconds * fps)
        self._lock         = threading.Lock()

        self.last_saved_path = None
        self.on_clip_ready   = None

    def push_frame(self, frame):
        resized = cv2.resize(frame, self.size)
        with self._lock:
            if self._recording:
                self._post_frames.append(resized.copy())
                if len(self._post_frames) >= self._post_needed:
                    self._recording = False
                    pre  = list(self._buffer)
                    post = list(self._post_frames)
                    self._post_frames = []
                    threading.Thread(
                        target=self._save_clip, args=(pre, post), daemon=True
                    ).start()
            else:
                self._buffer.append(resized.copy())

    def trigger(self, label: str = "INCIDENT", post_seconds: int = None, severity: str = "medium"):
        with self._lock:
            if self._recording:
                # If already recording but new trigger is higher severity, could extend?
                # For now, just maintain first trigger.
                return
            
            p_sec = post_seconds if post_seconds is not None else self.post_seconds
            self._post_needed = int(p_sec * self.fps)
            self._severity    = severity
            
            logger.warning(f"Incident triggered ({severity}): {label} (Post: {p_sec}s)")
            self._recording   = True
            self._post_frames = []
            self._current_label = label

    def _save_clip(self, pre_frames, post_frames):
        # Create incidents folder in root
        save_dir = os.path.join(os.getcwd(), "incidents")
        os.makedirs(save_dir, exist_ok=True)

        ts       = time.strftime("%Y%m%d_%H%M%S")
        filename = f"incident_{ts}.mp4"
        path     = os.path.join(save_dir, filename)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(path, fourcc, self.fps, self.size)

        for f in pre_frames + post_frames:
            writer.write(f)
        writer.release()

        logger.info(f"Incident clip saved: {path}")
        self.last_saved_path = path

        if self.on_clip_ready:
            self.on_clip_ready(path)
