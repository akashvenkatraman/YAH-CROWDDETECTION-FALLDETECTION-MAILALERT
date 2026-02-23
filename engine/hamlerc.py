
import os
import time
import random
from .utils import get_logger

logger = get_logger("HAMLERC_Core")

class HAMLERC:
    """
    Humanized Assistive Monitor for Live Environment Recognition and Contextual Response.
    Core logic for scene analysis, spatial reasoning, and voice narration.
    """
    def __init__(self, audio_manager):
        self.audio = audio_manager
        self.state = {
            "camera_on": False,
            "person_count": 0,
            "prev_person_count": 0,
            "persons": {}, # id -> data
            "objects": [],
            "last_summary": 0,
            "last_spoken": "",
            "start_time": time.time(),
            "first_scan": True
        }
        
        # Priority Constants
        self.P_CRITICAL = 0
        self.P_URGENT   = 1
        self.P_WARNING  = 1
        self.P_ALERT    = 1
        self.P_INFO     = 2

    def update_scene(self, person_detections, object_detections, camera_health="clear"):
        """
        Main entry point from the AI inference thread.
        """
        self.state["camera_on"] = True
        self.state["prev_person_count"] = self.state["person_count"]
        self.state["person_count"] = len(person_detections)
        
        new_persons = {}
        for p in person_detections:
            tid = p['id']
            zone = self._get_zone(p['box'])
            new_persons[tid] = {
                "zone": zone,
                "posture": p.get('posture', 'standing'),
                "distance": p.get('distance', 'nearby'),
                "moving_toward": p.get('moving_toward', False),
                "last_seen": time.time()
            }
        
        self.state["objects"] = []
        for o in object_detections:
            o["zone"] = self._get_zone(o['box'])
            self.state["objects"].append(o)

        # Check for Instant Events
        self._check_instant_events(new_persons)
        
        self.state["persons"] = new_persons

        # Check for Scheduled Update (Faster: 3s if busy, 6s if clear)
        threshold = 3.0 if self.state["person_count"] > 0 or self.state["objects"] else 6.0
        if time.time() - self.state["last_summary"] >= threshold:
            self._speak_scheduled_summary()
            self.state["last_summary"] = time.time()

    def _get_zone(self, box):
        """
        Map box coords to HAMLERC 9-zone system.
        """
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        
        # Horizontal (Left, Center, Right)
        if cx < 138: h_pos = "left"
        elif cx > 278: h_pos = "right"
        else: h_pos = "ahead"
        
        # Vertical/Distance (Far, Nearby, Near)
        if cy > 278: d_pos = "close" # Near -> close
        elif cy < 138: d_pos = "far"
        else: d_pos = "nearby"
        
        # Descriptive mapping
        zone_map = {
            ("far", "left"): "far on your left",
            ("far", "ahead"): "far ahead",
            ("far", "right"): "far on your right",
            ("nearby", "left"): "nearby to your left",
            ("nearby", "ahead"): "coming straight ahead",
            ("nearby", "right"): "nearby to your right",
            ("close", "left"): "close on your left",
            ("close", "ahead"): "very close ahead",
            ("close", "right"): "close on your right",
        }
        return zone_map.get((d_pos, h_pos), "nearby")

    def _check_instant_events(self, new_persons):
        # 1. Person Count Change
        if self.state["person_count"] > self.state["prev_person_count"]:
            if self.state["first_scan"]:
                self._speak_startup_scan()
                self.state["first_scan"] = False
            else:
                self._speak_if_new("Someone new has entered the scene.", self.P_ALERT)
        
        # 2. Sustained Critical Proximity (only trigger when someone stays close AND is in front)
        now = time.time()
        for tid, data in new_persons.items():
            zone = data.get("zone", "")
            # Determine if the person is close and ahead
            is_close_ahead = ("ahead" in zone and "close" in zone)

            prev = self.state.get("persons", {}).get(tid)
            # carry forward any previous close_start / alerted flags
            if prev:
                data["close_start"] = prev.get("close_start")
                data["alerted_close"] = prev.get("alerted_close", False)

            if is_close_ahead:
                if not data.get("close_start"):
                    # start timing how long they've been close-ahead
                    data["close_start"] = now
                else:
                    # if sustained for >1.0s and not yet alerted, trigger
                    elapsed = now - data["close_start"]
                    if elapsed >= 1.0 and not data.get("alerted_close"):
                        # concise urgent alert
                        self.audio.add_message("Warning: person very close ahead.", self.P_URGENT)
                        data["alerted_close"] = True
            else:
                # reset any transient close state if they moved away
                data.pop("close_start", None)
                data.pop("alerted_close", None)

    def _speak_scheduled_summary(self):
        # Provide a concise crowd summary: count + level
        count = self.state["person_count"]
        level = self._crowd_level(count)
        if count == 0:
            if not self.state["objects"]:
                self._speak_if_new(random.choice(["Path clear.", "All clear.", "No people nearby."]), self.P_INFO)
            else:
                objs = ", ".join({f"{o['label']} {o['zone']}" for o in self.state['objects']})
                self._speak_if_new(f"No people. I see: {objs}.", self.P_INFO)
        else:
            self._speak_if_new(f"I see {count} person{'s' if count>1 else ''}. Crowd is {level}.", self.P_INFO)

    def _speak_startup_scan(self):
        count = self.state['person_count']
        level = self._crowd_level(count)
        msg = f"Initial scan: {count} person{'s' if count!=1 else ''}. Crowd: {level}. Monitoring active."
        self._speak_if_new(msg, self.P_INFO)

    def greet(self):
        msg = "Hello. HAMLERC online. I'll tell you how many people are ahead and if the area is crowded."
        self._speak_if_new(msg, self.P_INFO)

    def first_startup_check(self):
        # In a real app, this would involve waiting for input
        # For now, we'll just check if preferences exist
        if not os.path.exists("hamlerc_preferences.json"):
            msg = "Hi. Choose voice: press F for female or A for male."
            self._speak_if_new(msg, self.P_CRITICAL)

    def _crowd_level(self, count: int) -> str:
        if count == 0:
            return "empty"
        if count == 1:
            return "sparse"
        if 2 <= count <= 3:
            return "light"
        if 4 <= count <= 6:
            return "moderate"
        return "crowded"

    def _speak_if_new(self, msg: str, priority: int = None, min_interval: float = 4.0):
        """
        Speak only if the same message wasn't spoken recently.
        Prevents random repeated alerts by comparing to last_spoken and time.
        """
        now = time.time()
        last = self.state.get("last_spoken", "")
        last_time = self.state.get("last_spoken_time", 0)
        if msg == last and (now - last_time) < min_interval:
            return
        # record and speak
        self.state["last_spoken"] = msg
        self.state["last_spoken_time"] = now
        if priority is None:
            priority = self.P_INFO
        self.audio.add_message(msg, priority)

