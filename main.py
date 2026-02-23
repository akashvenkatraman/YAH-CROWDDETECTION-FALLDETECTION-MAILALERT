
"""
main.py — Flask + SocketIO Unified Entry Point for Visual Assistant
Multi-User Edition with Database Authentication
Run:  python main.py
Open: http://localhost:5000
"""
import cv2
import time
import json
import os
import threading
import numpy as np
from flask import Flask, render_template, Response, request, jsonify, redirect, url_for, flash, send_from_directory
from flask_socketio import SocketIO, emit
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user

from engine.utils import get_logger
from engine.fall_detector import FallDetector
from engine.hamlerc import HAMLERC
from engine.audio_manager import AudioManager
from engine.incident_recorder import IncidentRecorder
from engine.alert_sender import AlertSender
from engine.crowd_density import CrowdDensityEstimator
from engine.impact_detector import ImpactDetector
from engine.database import (
    get_user_by_id, verify_user, create_user,
    get_user_config, save_user_config, get_latest_health_logs,
    save_incident, _patch, init_db, get_incidents,
    log_model_frame, log_telemetry, update_haptic_feedback, update_health_status,
    reset_health_alerts, log_event, migrate_json_config, get_latest_gps,
    upload_incident_video, update_gps_location,
    log_traffic, log_warning, update_daily_summary
)

logger     = get_logger("WebApp")
app        = Flask(__name__)
app.config["SECRET_KEY"] = "visual-assistant-2026-multi-user"
socketio   = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ── Flask-Login setup ──────────────────────────────────────────────────────────
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"

class User(UserMixin):
    def __init__(self, user_dict):
        self.id        = user_dict["id"]
        self.username  = user_dict["username"]
        self.full_name = user_dict.get("full_name", "")

@login_manager.user_loader
def load_user(user_id):
    u = get_user_by_id(int(user_id))
    return User(u) if u else None

# ── Constants ──────────────────────────────────────────────────────────────────
COCO_PERSON  = 0
COCO_CHAIR   = 56
COCO_COUCH   = 57
COCO_BED     = 59
COCO_TABLE   = 60
CLOSE_RATIO  = 0.12
NEARBY_RATIO = 0.04

# ── Helpers ────────────────────────────────────────────────────────────────────
def proximity_label(dist_m):
    """Proximity zones in meters for blind navigation."""
    if dist_m < 1.5: return "danger"   # Within 1.5m
    if dist_m < 3.0: return "moderate" # Within 3.0m
    if dist_m < 5.0: return "safe"     # Within 5.0m
    return "background" # Beyond 5m is ignored

def crowd_level(danger, moderate, safe):
    total = danger + moderate + safe
    if total >= 4: return "HIGH"
    if total >= 2: return "MEDIUM"
    if total >= 1: return "LOW"
    return "SAFE"

def voice_msg(danger, moderate, total, steer_hint=None, directions=None):
    """
    Generate detailed voice messages with spatial awareness.
    directions: list of (count, zone_label, clock_pos)
    """
    if total == 0:
        return "Path safe.", 2, 0.4
    
    parts = []
    if directions:
        # Group by label (danger first)
        for d_count, label, clock in directions:
            if label == "danger":
                parts.append(f"Person at {clock} o'clock, very close")
            elif label == "moderate":
                parts.append(f"Person at {clock} o'clock, moderate distance")
    else:
        # Fallback to simple count
        if danger:   parts.append(f"{danger} {'person' if danger==1 else 'people'} close")
        if moderate: parts.append(f"{moderate} {'person' if moderate==1 else 'people'} moderate distance")
    
    if steer_hint:
        parts.append(steer_hint)
    
    lvl    = crowd_level(danger, moderate, total - (danger + moderate))
    prefix = {"HIGH":"DANGER! ","MEDIUM":"Caution. ","LOW":""}[lvl]
    pri    = {"HIGH":0,"MEDIUM":1,"LOW":2}[lvl]
    vol    = 1.0 if (danger > 0) else 0.7
    return f"{prefix}{'. '.join(parts)}.", pri, vol

# ── Shared state ───────────────────────────────────────────────────────────────
state = {
    "running":       False,
    "paused":        False,
    "muted":         False,
    "source":        "0",       # Default camera index (0 = first camera)
    "raw_frame":     None,
    "latest_frame":  None,
    "stats":         {},
    "incidents":     [],
    "voice_cooldown": 3.0,
    "config":        {},        # Loaded per-user from DB
    "current_user_id": 1,       # TEMPORARY DEFAULT FOR BACKGROUND TEST
    "navigation_active": False,
    "nav_destination":   None,
}

# Shared objects
audio    = AudioManager()
hamlerc  = HAMLERC(audio)
recorder = IncidentRecorder()
sender   = AlertSender({})
_proc_thread = None
_cam_thread  = None

# ── Incident clip ready → send email ─────────────────────────────────────────
def on_clip_ready(path):
    """Callback when IncidentRecorder finishes saving a clip."""
    uid = state.get("current_user_id")
    if not uid: return

    # Always fetch fresh config and GPS
    cfg = get_user_config(uid)
    gps = get_latest_gps(uid)
    
    label = getattr(recorder, "_current_label", "Safety Incident")
    s = AlertSender(cfg)
    
    entry = {"time": time.strftime("%H:%M:%S"), "label": label, "clip": os.path.basename(path)}

    # Allow per-user suppression of automatic alerts (useful to avoid false positives)
    suppress_all = cfg.get("suppress_auto_alerts", False)
    suppress_impact = cfg.get("suppress_impact_alerts", False)

    # If this label looks like an impact-only warning and user has suppression enabled, skip emailing
    is_impact_label = "impact" in (label or "").lower()
    if is_impact_label and suppress_impact:
        entry["status"] = "Clip saved (impact alert suppressed by user settings)"
        logger.info(f"Impact alert suppressed for '{label}' (user opted out).")
    elif suppress_all:
        entry["status"] = "Clip saved (auto-alerts suppressed by user settings)"
        logger.info(f"Auto-alert suppressed for '{label}' (user opted out).")
    else:
        if s.is_configured():
            logger.info(f"Clip Ready: Sending automatic alert for '{label}' with GPS {gps}...")
            success = s.send_alert(label, path, gps_coords=gps)
            if success:
                entry["status"] = f"Email sent with clip to {cfg.get('caretaker_email')}"
                logger.info("✓ Alert email sent successfully.")
            else:
                entry["status"] = f"Email failed: {s.last_error}"
                logger.error(f"✗ Alert email failed: {s.last_error}")
        else:
            entry["status"] = "Clip saved (Email not configured)"
            logger.warning("Email not configured. Skipping alert transmission.")

    state["incidents"].insert(0, entry)
    
    # Upload to Supabase Storage for n8n/cloud access
    video_url = upload_incident_video(path)
    if video_url:
        entry["status"] += f" | Video uploaded to cloud"

    # Persist to database
    save_incident(
        user_id=uid,
        time_label=entry["time"],
        label=label,
        clip_name=entry["clip"],
        status=entry["status"],
        video_url=video_url
    )

    if len(state["incidents"]) > 50:
        state["incidents"].pop()
    socketio.emit("incidents_update", state["incidents"])
    
    # Reset health alerts in DB if this was a fall/impact
    reset_health_alerts(uid)
    
    # Auto-stop camera if it was started in background mode
    if state.get("was_auto_started"):
        logger.info("Stopping background camera threads after alert completion.")
        global _cam_thread, _proc_thread
        state["running"] = False
        if _cam_thread: _cam_thread.running = False
        if _proc_thread: _proc_thread.running = False
        _cam_thread = _proc_thread = None
        state["was_auto_started"] = False

recorder.on_clip_ready = on_clip_ready

# ── Background GPS Status Thread ──────────────────────────────────────────────
def health_db_worker():
    """Polls Supabase for gyro fall triggers or external health sensor triggers."""
    # Track last handled health log ID to prevent duplicates
    last_log_id = -1
    
    # Initialize last_log_id with current max to avoid retro-alerts
    try:
        from engine.database import get_latest_health_logs
        initial_logs = get_latest_health_logs(limit=1)
        if initial_logs:
            last_log_id = initial_logs[0]["id"]
            logger.info(f"Initialized health logs tracking at ID={last_log_id}")
    except Exception:
        pass

    while True:
        try:
            curr_uid = state.get("current_user_id")
            if curr_uid:
                config = get_user_config(curr_uid)
                
                # 1. Check for basic config flags (Gyro/Visual)
                is_gyro   = config.get("gyro", False)
                is_health = (config.get("fall_detected", False) or config.get("impact_detected", False))
                is_fresh  = not config.get("alert_sent", False)
                
                # 2. Check for External Health Logs Table entries
                ext_fall = False
                try:
                    from engine.database import get_latest_health_logs
                    recent_logs = get_latest_health_logs(limit=5)
                    for log_entry in recent_logs:
                        if log_entry["id"] > last_log_id:
                            if log_entry.get("fall_detected") == True:
                                ext_fall = True
                                logger.warning(f"EXTERNAL LOG FALL DETECTED: Log ID {log_entry['id']}")
                                last_log_id = log_entry["id"]
                                break # Found a fresh fall
                            # Even if no fall, update last_log_id to skip these rows next time
                            last_log_id = max(last_log_id, log_entry["id"])
                except Exception as log_err:
                    logger.debug(f"Log polling err: {log_err}")

                # Always show poll status every 15 seconds for traceability
                now = time.time()
                if now - getattr(health_db_worker, '_last_trace', 0) > 15:
                    logger.info(f"[HealthWorker] Poll — gyro={is_gyro} health={is_health} ext_fall={ext_fall} fresh={is_fresh} last_id={last_log_id}")
                    health_db_worker._last_trace = now

                if (is_gyro or is_health or ext_fall) and is_fresh:
                    # Determine label
                    is_ai_fall = config.get("fall_detected") == True
                    is_instant = (ext_fall and is_ai_fall) # Multi-source confirmation
                    
                    if is_gyro: etype = "GYRO FALL DETECTED"
                    elif config.get("impact_detected"): etype = "IMPACT DETECTED"
                    elif ext_fall: 
                        etype = "MULTI-SOURCE FALL CONFIRMED" if is_ai_fall else "EXTERNAL HEALTH LOG FALL"
                    else: etype = "PERSON FALL DETECTED"
                    
                    if is_instant:
                        logger.warning(f"INSTANT SYNC: Multi-source fall confirmed for user {curr_uid}")
                    else:
                        logger.warning(f"BACKGROUND ALERT SYNC: {etype} for user {curr_uid}")
                    
                    # Check user preferences: optionally suppress automatic alerts
                    if config.get("suppress_auto_alerts", False):
                        logger.info(f"Auto-alert suppressed by user config for user {curr_uid}. Skipping background capture.")
                        continue
                    # 0. Check if camera is running. If not, start it in "background" mode
                    if not state["running"]:
                        logger.info("Auto-starting camera for background alert...")
                        u_cfg = get_user_config(curr_uid)
                        src = u_cfg.get("camera_source", "0")
                        
                        state["source"]  = src
                        state["running"] = True
                        state["paused"]  = False
                        
                        global _cam_thread, _proc_thread
                        _cam_thread = CameraThread(src)
                        _cam_thread.start()
                        _proc_thread = ProcessingThread()
                        _proc_thread.start()
                        state["was_auto_started"] = True
                        # Give it a second to initialize
                        time.sleep(2)
                    
                    # 1. Immediately lock alert_sent = True
                    from engine.database import _patch
                    _patch("va_caretaker_config", {"alert_sent": True}, {"user_id": f"eq.{curr_uid}"})
                    
                    # 2. Trigger local recording (30s as per Silent Guardian spec)
                    # The alert email and reset are handled by on_clip_ready once the recording finish.
                    recorder.trigger(etype, post_seconds=30)
                    
                    # 3. Voice feedback
                    if not state["muted"]:
                        voice = f"Warning! {etype}. Alerting caretaker."
                        audio.add_message(voice, priority=0)

                    # 4. Notify dashboard
                    socketio.emit("impact", {"label": etype, "time": time.strftime("%H:%M:%S"), "recorded": True})
                
        except Exception as e:
            logger.debug(f"Health DB worker error: {e}")
        time.sleep(3) # Poll every 3s for faster response

threading.Thread(target=health_db_worker, daemon=True).start()

# ── Camera thread (NEVER dies unless explicitly stopped) ─────────────────────
class CameraThread(threading.Thread):
    def __init__(self, source):
        super().__init__(daemon=True)
        self.source  = source
        self.running = True

    def _try_open(self, idx, backend_id, backend_name):
        """Try to open a camera and verify it actually delivers frames."""
        try:
            cap = cv2.VideoCapture(idx, backend_id)
            if not cap.isOpened():
                return None
            # Verify the camera actually delivers frames (disabled cams open but give nothing)
            for attempt in range(5):
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    logger.info(f"✓ Camera {idx} works with {backend_name} (frame on attempt {attempt+1})")
                    return cap
                time.sleep(0.1)
            # Opened but no frames — disabled or ghost camera
            logger.debug(f"Camera {idx} opened with {backend_name} but gives no frames — skipping")
            cap.release()
        except Exception:
            pass
        return None

    def _open_camera(self, preferred_source):
        """Find a working camera. Verify frames are actually delivered."""
        backends = [
            ("MSMF",    cv2.CAP_MSMF),
            ("ANY",     cv2.CAP_ANY),
        ]

        # Build scan order: preferred source first, then all others 0-5
        indices = [preferred_source]
        for i in range(6):
            if i != preferred_source:
                indices.append(i)

        for idx in indices:
            for name, backend in backends:
                cap = self._try_open(idx, backend, name)
                if cap is not None:
                    if idx != preferred_source:
                        logger.info(f"Using camera {idx} instead of requested {preferred_source}")
                    return cap

        return None

    def run(self):
        src_raw = self.source
        source  = int(src_raw) if str(src_raw).isdigit() else src_raw

        logger.info(f"Scanning for working camera (preferred index: {source})...")
        cap = self._open_camera(source)
        if cap is None:
            logger.error("No working camera found. Will keep retrying every 3s...")
            while self.running:
                time.sleep(3)
                cap = self._open_camera(source)
                if cap is not None:
                    break
            if not self.running:
                return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        logger.info("Camera thread started — streaming frames.")
        fail_count = 0

        while self.running:
            try:
                if not cap.isOpened():
                    logger.warning("Camera lost. Reconnecting...")
                    cap = self._open_camera(source)
                    if cap is None:
                        time.sleep(3)
                        continue
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    fail_count = 0

                ret, frame = cap.read()
                if not ret:
                    fail_count += 1
                    if fail_count > 30:
                        logger.warning(f"Too many failed reads ({fail_count}). Scanning all cameras...")
                        cap.release()
                        time.sleep(1)
                        cap = self._open_camera(source)
                        fail_count = 0
                    else:
                        time.sleep(0.03)
                    continue

                fail_count = 0
                state["raw_frame"] = frame
                recorder.push_frame(frame)

                # ── DRAW HUD OVERLAY ─────────────────────────────────────────
                display = frame.copy()
                h, w = display.shape[:2]
                st = state.get("stats", {})

                lvl = st.get("level", "LOW")
                hud_bg = {"HIGH":(30,30,180),"MEDIUM":(30,90,180),"LOW":(20,100,40)}.get(lvl, (20,100,40))
                cv2.rectangle(display, (0,0), (w, 38), hud_bg, -1)
                cv2.putText(display,
                    f"Crowd:{lvl}  Close:{st.get('close',0)}  Nearby:{st.get('nearby',0)}  Total:{st.get('total',0)}",
                    (8,25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255,255,255), 1)

                if st.get("impact", False):
                    lbl_text = "SAFETY ALERT" if st.get("recorded", False) else "PROXIMITY WARNING"
                    cv2.rectangle(display, (0,0), (w,h), (0,0,200), 6)
                    cv2.putText(display, lbl_text, (10, h//2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

                _, jpeg = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 65])
                state["latest_frame"] = jpeg.tobytes()

            except Exception as e:
                logger.error(f"Camera error: {e}")
                time.sleep(0.5)

        if cap:
            cap.release()
        logger.info("Camera thread stopped.")

# ── Processing thread ──────────────────────────────────────────────────────────
class ProcessingThread(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self._last_state  = (-1, -1, -1) # (danger, moderate, total)
        self._last_voice  = 0
        self._last_safe_update = 0
        self._close_start_ts = 0
        self._impact_ts   = 0
        self._last_tan_log = 0
        self._last_wan_log = 0
        self._last_som_log = 0
        self._pending_warnings = 0
        self.running      = True
        self.impact_det   = ImpactDetector(spike_multiplier=12.0, min_baseline=3.0, cooldown_secs=10.0)
        self.fall_det     = FallDetector(frame_h=416, frame_w=416)
        self.alert_sender = None # Initialized per user in run()

    def run(self):
        def trigger_alert(label, msg=None, record=False, user_id=None):
            if record:
                recorder.trigger(label)
            self._impact_ts = time.time()
            self._last_recorded = record
            if not state["muted"]:
                voice = msg if msg else f"Warning! {label}."
                audio.add_message(voice + (" Alerting caretaker." if record else ""), priority=0)
            
            socketio.emit("impact", {"label": label, "time": time.strftime("%H:%M:%S"), "recorded": record})
            
            # PERFECT SYNC: If we are alerting with a record, tell the DB worker to send an Email
            if record and user_id:
                is_impact = "IMPACT" in (label or "").upper()
                update_health_status(user_id, fall=(not is_impact), impact=is_impact, severity="high")
                # We specifically don't set alert_sent=True here; we want the worker to see it
                from engine.database import _patch
                _patch("va_caretaker_config", {"alert_sent": False}, {"user_id": f"eq.{user_id}"})

        # Capture user_id in lambda for sync
        # ImpactDetector disabled to avoid false positives from camera movement
        # self.impact_det.on_impact = lambda lbl: trigger_alert(lbl, "Warning! Impact detected", record=True, user_id=state.get("current_user_id"))
        detector = CrowdDensityEstimator(model_path="yolov8n.pt")
        prev_gray = None

        while self.running:
            try:
                if state["paused"] or state.get("raw_frame") is None:
                    time.sleep(0.1)
                    continue

                frame = state["raw_frame"]
                if frame is None:
                    time.sleep(0.1)
                    continue
                frame = frame.copy()
                h0, w0 = frame.shape[:2]
                now    = time.time()

                # ImpactDetector update disabled (avoid pixel-spike false positives)
                # try:
                #     self.impact_det.update(cv2.resize(frame, (320, 240)))
                # except Exception:
                #     pass

                small = cv2.resize(frame, (416, 416))
                try:
                    # Use track=True for persistent IDs needed by FallDetector
                    # Reverting to track but with better error handling and logging
                    results = detector.model.track(small, persist=True, conf=0.25, verbose=False)
                    
                    if not results or len(results) == 0:
                        if now - getattr(self, "_last_log_print", 0) > 3.0:
                            logger.debug("YOLO: No results returned from model.")
                            self._last_log_print = now
                        continue
                except Exception as e:
                    logger.error(f"YOLO Track Error: {e}")
                    continue

                result = results[0]
                danger_c = moderate_c = safe_c = extra_c = 0
                frame_area = 416 * 416
                
                # Aggregate values per frame
                any_left = 0
                any_right = 0
                min_dist = 10.0
                
                person_detections = [] 
                scene_directions = [] 
                object_detections = [] 

                if result.boxes is not None:
                    for box in result.boxes:
                        try:
                            # Safer extraction
                            cls_id = int(box.cls[0].item())
                            xyxy = box.xyxy[0].cpu().numpy()
                            x1, y1, x2, y2 = xyxy
                            
                            ratio  = ((x2-x1)*(y2-y1)) / frame_area

                            if cls_id == COCO_PERSON:
                                center_x = (x1 + x2) / 2
                                is_left  = 1 if center_x < 208 else 0
                                is_right = 1 if center_x >= 208 else 0
                                
                                approx_dist = 0.5 / (ratio ** 0.5) if ratio > 0 else 10.0
                                label = proximity_label(approx_dist)

                                # Clock pos
                                rel_x = (center_x / 416) * 2 - 1 
                                clock_val = 12 + int(rel_x * 3)
                                if clock_val > 12: clock_val -= 12
                                if clock_val == 0: clock_val = 12

                                if label != "background":
                                    scene_directions.append((1, label, clock_val))

                                if label == "danger": 
                                    danger_c  += 1
                                    any_left  = max(any_left, is_left)
                                    any_right = max(any_right, is_right)
                                    min_dist  = min(min_dist, approx_dist)
                                elif label == "moderate": 
                                    moderate_c += 1
                                elif label == "safe":
                                    safe_c += 1
                                else:
                                    extra_c += 1 # background count
                                
                                # Tracking ID check
                                tid = int(box.id[0].item()) if box.id is not None else -1
                                if tid != -1:
                                    person_detections.append((tid, [x1, y1, x2, y2]))
                            
                            elif cls_id in [COCO_CHAIR, COCO_COUCH, COCO_BED, COCO_TABLE]:
                                object_detections.append((cls_id, [x1, y1, x2, y2]))
                        except Exception:
                            continue

                total_c = danger_c + moderate_c + safe_c + extra_c
                if total_c > 0 and now - getattr(self, "_last_log_print", 0) > 3.0:
                    logger.info(f"YOLO detections: {total_c} people ({danger_c} close, {moderate_c} nearby)")
                    self._last_log_print = now

                # Update haptic feedback (throttled to 5Hz)
                if not hasattr(self, "_last_haptic_update"):
                    self._last_haptic_update = 0
                
                user_id = state.get("current_user_id")
                if user_id and (now - self._last_haptic_update > 0.2):
                    if danger_c > 0:
                        update_haptic_feedback(user_id, any_left, any_right, min_dist)
                    else:
                        update_haptic_feedback(user_id, 0, 0, 0.0)
                    self._last_haptic_update = now

                lvl     = crowd_level(danger_c, moderate_c, safe_c)

                # ── AntiGravity Fall Detection Analysis ────────────────────────
                is_fall_now = False
                if user_id:
                    fall_events = self.fall_det.process_frame(person_detections)
                    if fall_events:
                        is_fall_now = True
                        for ev in fall_events:
                            tid = ev["track_id"]
                            etype = ev["type"]
                            conf = ev["confidence"]
                            sev = ev["severity"]
                            
                            # SINK to analytics table ONLY if proximity threat exists
                            if danger_c > 0 or moderate_c > 0:
                                label = f"AntiGravity Alert: {etype.upper()} (conf {conf:.2f})"
                                # Sink to health_logs (the worker will see this and trigger Alert)
                                update_health_status(user_id, fall=(etype == "fall"), impact=(etype == "impact"), severity="high")
                                
                                # Set DB extra metadata for telemetry
                                log_event(user_id, etype, sev, conf, {"stillness": ev.get("stillness", 0)})
                                
                                self.fall_det.mark_alert_sent(tid)
                                logger.info(f"AI Detection SINKED to health_logs: {etype}")
                            else:
                                # Log but don't shout or sink
                                logger.debug(f"AI suppressed alert for {etype} (no close person detected)")

                # Steering guidance logic
                steer_hint = None
                if danger_c > 0:
                    if any_left and not any_right: steer_hint = "Move right."
                    elif any_right and not any_left: steer_hint = "Move left."
                
                # Ensure all values are standard Python types (JSON serializable)
                min_dist_f = float(min_dist)
                danger_f = int(danger_c)
                moderate_f = int(moderate_c)
                safe_f = int(safe_c)
                total_f = int(total_c)

                stats_payload = {
                    "close": danger_f, "nearby": moderate_f,
                    "far":   safe_f,   "total":  total_f,
                    "level": lvl,     "stationary": False,
                    "impact": (now - self._impact_ts < 3.0),
                    "recorded": getattr(self, "_last_recorded", False),
                    "is_left": int(any_left), "is_right": int(any_right), "min_dist": min_dist_f
                }

                # ── Real-time Analytics Logging ─────────────────────────────
                if user_id and (now - getattr(self, "_last_model_frame_log", 0) > 1.0):
                    z_status = f"{danger_f}D, {moderate_f}M, {safe_f}S"
                    log_model_frame(user_id, total_f, z_status)
                    self._last_model_frame_log = now

                # ── HAMLERC Scene Analysis ───────────────────────────────────
                p_list = []
                for tid, box in person_detections:
                    # Use helper methods for better state mapping
                    posture = self.fall_det.get_posture(tid)
                    approaching = self.fall_det.is_approaching(tid)

                    p_list.append({
                        "id": tid,
                        "box": box,
                        "posture": posture,
                        "distance": proximity_label(min_dist),
                        "moving_toward": approaching
                    })
                
                # Objects
                o_list = []
                for cls_id, box in object_detections:
                    label = {COCO_CHAIR:"chair", COCO_COUCH:"sofa", COCO_BED:"bed", COCO_TABLE:"table"}.get(cls_id, "object")
                    o_list.append({
                        "label": label,
                        "box": box,
                        "is_hazard": True if label in ["chair", "table"] else False
                    })

                # Update HAMLERC
                hamlerc.update_scene(p_list, o_list)

                # Sync dashboard last spoken using safe attribute
                latest = audio.last_spoken or "-"
                if latest != state.get("last_spoken") and latest != "-":
                    state["last_spoken"] = latest
                    socketio.emit("voice_update", {"msg": latest})

                # ── Telemetry Logging Logic ───────────────────────────────────
                if now - getattr(self, "_last_model_log", 0) > 1.5: # Every 1.5s
                    uid = state.get("current_user_id")
                    if uid:
                        gps = get_latest_gps(uid)
                        
                        # Determine danger type
                        d_type = "None"
                        d_details = {"zones": [], "approaching": False, "postures": {}}
                        
                        if is_fall_now:
                            d_type = "Posture"
                            d_details["reason"] = "Fall Detected"
                        elif danger_c > 0:
                            d_type = "Proximity"
                            d_details["danger_count"] = danger_c
                        elif any(p["moving_toward"] for p in p_list):
                            d_type = "Movement"
                            d_details["approaching"] = True
                            
                        # Basic summary of postures in frame
                        for p in p_list:
                            pos = p.get("posture", "unknown")
                            d_details["postures"][pos] = d_details["postures"].get(pos, 0) + 1

                        log_telemetry(
                            user_id=uid,
                            person_count=total_c,
                            risk_level=lvl,
                            lat=gps.get("lat", 12.99031),
                            lon=gps.get("lon", 80.24892),
                            fall_detected=is_fall_now,
                            danger_type=d_type,
                            danger_details=d_details
                        )
                        
                        # ── Tan/Wan/Som Feature Integration ──────────────────
                        # Traffic (Tan) every 10s
                        if now - self._last_tan_log > 10.0:
                            log_traffic(uid, total_c, lvl)
                            self._last_tan_log = now
                        
                        # Warnings (Wan) on danger - throttled 10s
                        if d_type != "None" and now - self._last_wan_log > 10.0:
                            log_warning(uid, d_type, "warning", d_details)
                            self._last_wan_log = now
                            self._pending_warnings += 1

                        # Daily Summary (Som) every 60s
                        if now - self._last_som_log > 60.0:
                            update_daily_summary(uid, people_inc=total_c, warning_inc=self._pending_warnings)
                            self._pending_warnings = 0
                            self._last_som_log = now

                        self._last_model_log = now

                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                stationary = prev_gray is not None and np.mean(cv2.absdiff(prev_gray, gray)) < 4.0
                prev_gray = gray
                stats_payload["stationary"] = stationary

                # ── Proximity Alert Trigger (Voice only, no recording) ──────
                if danger_c > 0 and now - self._impact_ts > 15.0:
                    trigger_alert(f"Persistent danger: {danger_c} people", "CAUTION! Persistent danger detected", record=False)

                # ── Real-time Health Telemetry (UI) ──────────────────────────
                if user_id:
                    # Find highest confidence across all tracked people
                    max_conf = 0.0
                    current_sev = "normal"
                    active_label = "Monitoring person tracking and impact signals..."
                    
                    for tid, tracker in self.fall_det.trackers.items():
                        # Simple peek into triggers without full analysis per frame if already handled
                        triggers = 0
                        history = list(tracker.history)
                        if len(history) >= 5:
                            # 1. Horizontal?
                            if any(h["width"] > h["height"] for h in history[-15:]): triggers += 1
                            # 2. Dropping?
                            if history[-1]["center_y"] - history[-5]["center_y"] > (self.fall_det.frame_h * 0.4): triggers += 1
                            # 3. Collapsing? (Area)
                            if len(history) >= 10 and history[-1]["area"] / history[-10]["area"] < 0.5: triggers += 1
                        
                        conf = triggers / 3.0
                        if conf > max_conf:
                            max_conf = conf
                            if conf >= 0.75:
                                current_sev = "high" if tracker.is_motionless else "medium"
                                active_label = f"WARNING: Potential fall signature detected ({int(conf*100)}%)"
                            elif conf > 0.3:
                                current_sev = "low"
                                active_label = "Caution: Anomalous body position detected."

                    socketio.emit("health_update", {
                        "confidence": max_conf,
                        "severity": current_sev,
                        "label": active_label
                    })

                state["stats"] = stats_payload
                try:
                    socketio.emit("stats", stats_payload)
                except Exception as e:
                    logger.debug(f"Stats emission error (likely JSON): {e}")
                time.sleep(0.05)

            except Exception as e:
                logger.error(f"AI Error (continuing): {e}")
                time.sleep(2)

    def stop(self):
        self.running = False


def generate_frames():
    while state["running"]:
        frame = state.get("latest_frame")
        if frame:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.04)

# ── Routes: Authentication ────────────────────────────────────────────────────

@app.route("/static/<path:path>")
def send_static(path):
    return send_from_directory("static", path)

@app.route("/manifest.json")
def manifest():
    return send_from_directory("static", "manifest.json")

@app.route("/sw.js")
def service_worker():
    return send_from_directory("static", "sw.js")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = verify_user(username, password)
        if user:
            login_user(User(user), remember=True)
            # Load this user's config into shared state
            cfg = get_user_config(user["id"])
            state["config"] = cfg
            state["current_user_id"] = user["id"]
            state["source"] = cfg.get("camera_source", "0")
            logger.info(f"User '{username}' logged in (id={user['id']})")
            return redirect(url_for("index"))
        return render_template("login.html", error="Invalid username or password")
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm  = request.form.get("confirm_password", "")
        full_name = request.form.get("full_name", "").strip()

        if not username or not password:
            return render_template("register.html", error="Username and password are required")
        if len(password) < 4:
            return render_template("register.html", error="Password must be at least 4 characters")
        if password != confirm:
            return render_template("register.html", error="Passwords do not match")

        user_id = create_user(username, password, full_name)
        if user_id is None:
            return render_template("register.html", error="Username already taken")

        return render_template("register.html", success="Account created! You can now sign in.")
    return render_template("register.html")


@app.route("/logout")
@login_required
def logout():
    global _proc_thread, _cam_thread
    # Stop camera/AI for this user
    state["running"] = False
    if _cam_thread:
        _cam_thread.running = False
        _cam_thread = None
    if _proc_thread:
        _proc_thread.running = False
        _proc_thread = None
    state["latest_frame"] = None
    state["raw_frame"] = None
    state["current_user_id"] = None
    logout_user()
    return redirect(url_for("login"))


# ── Routes: Dashboard ─────────────────────────────────────────────────────────

@app.route("/video_feed")
@login_required
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/")
@login_required
def index():
    return render_template("index.html",
                           user=current_user,
                           camera_source=state.get("source", "0"))

@app.route("/simulation")
@login_required
def simulation():
    return render_template("n8n_simulation.html")

@app.route("/api/config", methods=["GET", "POST"])
@login_required
def config_endpoint():
    global sender
    user_id = current_user.id

    if request.method == "GET":
        cfg = get_user_config(user_id)
        return jsonify(cfg)

    # POST — save to DB and rebuild
    data = request.json
    data["camera_source"] = data.get("camera_source", state.get("source", "0"))
    save_user_config(user_id, data)
    state["config"] = get_user_config(user_id)
    state["source"] = data.get("camera_source", "0")
    sender = AlertSender(state["config"])
    logger.info(f"Config saved for user {user_id}: {state['config'].get('sender_email')} -> {state['config'].get('caretaker_email')}")
    return jsonify({"ok": True, "config": state["config"]})

@app.route("/api/incidents")
@login_required
def incidents():
    from engine.database import get_incidents
    db_incidents = get_incidents(current_user.id)
    # Map database format to UI format
    formatted = []
    for inc in db_incidents:
        formatted.append({
            "time": inc.get("time_label", ""),
            "label": inc.get("label", ""),
            "clip": inc.get("clip_name", ""),
            "status": inc.get("status", "")
        })
    return jsonify(formatted)

@app.route("/incidents/<path:filename>")
@login_required
def serve_clip(filename):
    from flask import send_from_directory
    save_dir = os.path.join(os.getcwd(), "incidents")
    return send_from_directory(save_dir, filename)

@app.route("/api/model_logs")
@login_required
def model_logs_api():
    try:
        from engine.database import _get
        # Fetch latest 10 model frames logged
        rows = _get("va_model_logs", {
            "user_id": f"eq.{current_user.id}",
            "order": "created_at.desc",
            "limit": "10"
        })
        return jsonify(rows)
    except Exception:
        return jsonify([])

@app.route("/api/tan")
@login_required
def tan_api():
    try:
        from engine.database import _get
        rows = _get("va_tan", {
            "user_id": f"eq.{current_user.id}",
            "order": "created_at.desc",
            "limit": "20"
        })
        return jsonify(rows)
    except Exception:
        return jsonify([])

@app.route("/api/wan")
@login_required
def wan_api():
    try:
        from engine.database import _get
        rows = _get("va_wan", {
            "user_id": f"eq.{current_user.id}",
            "order": "created_at.desc",
            "limit": "20"
        })
        return jsonify(rows)
    except Exception:
        return jsonify([])

@app.route("/api/som")
@login_required
def som_api():
    try:
        from engine.database import _get
        rows = _get("va_som", {
            "user_id": f"eq.{current_user.id}",
            "order": "date.desc",
            "limit": "10"
        })
        return jsonify(rows)
    except Exception:
        return jsonify([])

@app.route("/api/test_alert", methods=["POST"])
@login_required
def test_alert():
    global sender
    user_id = current_user.id
    cfg = get_user_config(user_id)
    sender = AlertSender(cfg)
    if not sender.is_configured():
        return jsonify({"ok": False, "error": "Email not configured. Fill in Sender Email, App Password, and Caretaker Email, then Save."})

    # ── Run everything in a background thread to avoid HTTP timeout ──
    def _run_test_clip():
        try:
            gps   = get_latest_gps(user_id)
            label = "TEST ALERT — Visual Assistant System Check"

            # ── CASE A: Camera is already running — use existing pre-buffer ──
            if state.get("running") and recorder:
                logger.info("[TestAlert] Camera ON — triggering clip from pre-buffer + 15s live")
                socketio.emit("test_alert_result", {
                    "ok": None,
                    "msg": "📹 Camera active — recording clip + pre-roll, then sending Email & SMS…"
                })

                # One-shot callback override: intercept next clip_ready for this test
                _orig_callback = recorder.on_clip_ready

                def _test_clip_done(path):
                    # Restore original callback immediately
                    recorder.on_clip_ready = _orig_callback

                    # Send the email with real clip + GPS
                    gps_fresh = get_latest_gps(user_id)
                    test_sender = AlertSender(cfg)
                    ok = test_sender.send_alert(label, clip_path=path, gps_coords=gps_fresh)

                    clip_name = os.path.basename(path)
                    if ok:
                        socketio.emit("test_alert_result", {"ok": True,
                        "msg": f"✅ Test Alert (Email & SMS) sent for {cfg.get('person_name', 'user')} with clip {clip_name}"})
                        logger.info(f"[TestAlert] ✅ Sent clip {clip_name} to {cfg['caretaker_email']}")
                    else:
                        socketio.emit("test_alert_result", {"ok": False,
                            "error": test_sender.last_error or "SMTP failed — check App Password"})
                        logger.error(f"[TestAlert] ✗ Email failed: {test_sender.last_error}")

                    # Also log as an incident in Events tab
                    entry = {"time": time.strftime("%H:%M:%S"), "label": label, "clip": clip_name,
                             "status": f"Test alert — sent to {cfg.get('caretaker_email')}"}
                    state["incidents"].insert(0, entry)
                    save_incident(user_id=user_id, time_label=entry["time"],
                                  label=label, clip_name=clip_name, status=entry["status"])
                    socketio.emit("incidents_update", state["incidents"])

                    # Restore regular fall-detection callback
                    recorder.on_clip_ready = on_clip_ready

                recorder.on_clip_ready = _test_clip_done
                recorder._current_label = label
                recorder.trigger(label, post_seconds=5)  # 5s post + pre-buffer = fast clip

            # ── CASE B: Camera is OFF — start a temporary recording session ──
            else:
                logger.info("[TestAlert] Camera OFF — starting temp capture for 20s clip")
                socketio.emit("test_alert_result", {
                    "ok": None,
                    "msg": "📷 Camera off — starting capture for ~20s clip, then sending Email & SMS…"
                })

                src = cfg.get("camera_source", "0")
                cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
                if not cap.isOpened():
                    socketio.emit("test_alert_result", {"ok": False,
                        "error": "Cannot open camera. Start camera first or plug one in."})
                    return

                # Collect ~5 seconds at 15fps (fast — camera-off mode)
                collect_fps = 15
                collect_sec = 5
                frames = []
                start = time.time()
                while time.time() - start < collect_sec:
                    ret, frame = cap.read()
                    if ret:
                        frames.append(cv2.resize(frame, (640, 480)))
                    time.sleep(1 / collect_fps)
                cap.release()

                if not frames:
                    socketio.emit("test_alert_result", {"ok": False,
                        "error": "No frames captured from camera."})
                    return

                # Save clip directly
                save_dir = os.path.join(os.getcwd(), "incidents")
                os.makedirs(save_dir, exist_ok=True)
                ts       = time.strftime("%Y%m%d_%H%M%S")
                clip_path = os.path.join(save_dir, f"test_alert_{ts}.mp4")
                writer = cv2.VideoWriter(clip_path, cv2.VideoWriter_fourcc(*"mp4v"), collect_fps, (640, 480))
                for f in frames:
                    writer.write(f)
                writer.release()
                logger.info(f"[TestAlert] Temp clip saved: {clip_path} ({len(frames)} frames)")

                # Send with GPS
                gps_fresh   = get_latest_gps(user_id)
                test_sender = AlertSender(cfg)
                ok = test_sender.send_alert(label, clip_path=clip_path, gps_coords=gps_fresh)

                clip_name = os.path.basename(clip_path)
                if ok:
                    socketio.emit("test_alert_result", {"ok": True,
                        "msg": f"✅ Test Alert (Email & SMS) sent for {cfg.get('person_name', 'user')} with clip {clip_name}"})
                else:
                    socketio.emit("test_alert_result", {"ok": False,
                        "error": test_sender.last_error or "SMTP failed — check App Password"})

                # Log as incident
                entry = {"time": time.strftime("%H:%M:%S"), "label": label, "clip": clip_name,
                         "status": f"Test clip — sent to {cfg.get('caretaker_email')}"}
                state["incidents"].insert(0, entry)
                save_incident(user_id=user_id, time_label=entry["time"],
                              label=label, clip_name=clip_name, status=entry["status"])
                socketio.emit("incidents_update", state["incidents"])

        except Exception as e:
            logger.exception(f"[TestAlert] Unexpected error: {e}")
            socketio.emit("test_alert_result", {"ok": False, "error": f"Unexpected error: {e}"})

    threading.Thread(target=_run_test_clip, daemon=True).start()
    return jsonify({"ok": True, "sending": True,
                    "msg": "Recording clip in background — result via socket…"})

@app.route("/api/trigger_n8n_test", methods=["POST"])
@login_required
def trigger_n8n_test():
    user_id = current_user.id
    try:
        # Set fall_detected=True and alert_sent=False to trigger n8n workflow
        _patch("va_caretaker_config", {"fall_detected": True, "alert_sent": False}, {"user_id": f"eq.{user_id}"})
        logger.info(f"n8n Alert Manually Triggered for user {user_id}")
        return jsonify({"ok": True, "msg": "n8n Alert Triggered! Check your Gmail/Telegram/SMS."})
    except Exception as e:
        logger.error(f"Failed to trigger n8n alert: {e}")
        return jsonify({"ok": False, "error": str(e)})

@app.route("/api/user")
@login_required
def user_info():
    return jsonify({
        "username": current_user.username,
        "full_name": current_user.full_name,
        "id": current_user.id,
    })

# ── SocketIO events ───────────────────────────────────────────────────────────

@socketio.on("start_camera")
def handle_start(data):
    global _proc_thread, _cam_thread
    if state["running"]:
        return
    source = data.get("source") or state.get("source") or "0"
    state["source"]  = source
    state["running"] = True
    state["paused"]  = False

    _cam_thread = CameraThread(source)
    _cam_thread.start()

    _proc_thread = ProcessingThread()
    _proc_thread.start()
    
    # HAMLERC Startup Sequence
    hamlerc.greet()
    hamlerc.first_startup_check()
    
    emit("camera_status", {"running": True})

@socketio.on("hamlerc_command")
def handle_hamlerc_cmd(data):
    cmd = data.get("command")
    val = data.get("value")
    
    if cmd == "set_gender":
        audio.set_gender(val)
        audio.add_message(f"Voice changed to {val}.", priority=0)
    elif cmd == "volume_up":
        vol = min(1.0, audio._volume + 0.1)
        audio.set_volume(vol)
        audio.add_message("Volume increased.", priority=0)
    elif cmd == "volume_down":
        vol = max(0.0, audio._volume - 0.1)
        audio.set_volume(vol)
        audio.add_message("Volume decreased.", priority=0)
    elif cmd == "set_volume":
        audio.set_volume(val)
        audio.add_message(f"Volume set to {int(val*100)} percent.", priority=0)
    elif cmd == "set_speed":
        audio.set_speed(val)
        audio.add_message(f"Speech rate set to {val} words per minute.", priority=0)
    elif cmd == "set_speed_delta":
        rate = audio._wpm + val
        audio.set_speed(rate)
        msg = "Speaking faster." if val > 0 else "Speaking slower."
        audio.add_message(msg, priority=0)
    elif cmd == "toggle_mute":
        is_muted = audio.toggle_mute()
        msg = "Audio muted." if is_muted else "Audio unmuted."
        audio.add_message(msg, priority=0)
    elif cmd == "reset":
        audio._volume = 0.8
        audio._gender = "female"
        audio._wpm = 160
        audio._muted = False
        audio.save_preferences()
        audio.add_message("HAMLERC settings have been reset to default.", priority=0)
    elif cmd == "test_voice":
        audio.add_message("Hello, I am HAMLERC. Your visual navigation assistant is ready.", priority=0)
    
    socketio.emit("hamlerc_status", {
        "gender": audio._gender,
        "volume": audio._volume,
        "wpm": audio._wpm,
        "muted": audio._muted
    })

@socketio.on("update_gps")
def handle_update_gps(data):
    uid = current_user.id if current_user.is_authenticated else state.get("current_user_id")
    if not uid: return
    
    lat = data.get("lat")
    lon = data.get("lon")
    if lat and lon:
        update_gps_location(uid, lat, lon)
        # Notify UI if needed
        emit("gps_update", {"status": "Location locked", "lat": lat, "lon": lon})


@socketio.on("stop_camera")
def handle_stop():
    global _proc_thread, _cam_thread
    state["running"] = False
    state["paused"]  = False
    if _cam_thread:
        _cam_thread.running = False
        _cam_thread = None
    if _proc_thread:
        _proc_thread.running = False
        _proc_thread = None
    state["latest_frame"] = None
    state["raw_frame"]    = None
    state["stats"]        = {}
    emit("camera_status", {"running": False})
    logger.info("Camera stopped by user.")

@socketio.on("set_volume")
def handle_set_volume(data):
    """Handle volume slider changes from the frontend."""
    vol = data.get("volume", 0.8)
    audio.set_volume(float(vol))
    socketio.emit("hamlerc_status", {
        "gender": audio._gender,
        "volume": audio._volume,
        "wpm": audio._wpm,
        "muted": audio._muted
    })

@socketio.on("pause_camera")
def handle_pause(data):
    state["paused"] = data.get("paused", False)
    emit("camera_status", {"paused": state["paused"]})

@socketio.on("mute")
def handle_mute(data):
    state["muted"] = data.get("muted", False)
    vol = 0.0 if state["muted"] else 0.8
    audio.set_volume(vol)

# Simulate impact endpoint removed per user request (was used for manual testing)


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Initialize database
    init_db()

    # Migrate old JSON config if exists
    CONFIG_FILE = os.path.join(os.path.dirname(__file__), "caretaker_config.json")
    migrate_json_config(CONFIG_FILE, username="admin", password="admin123")

    print("=" * 60)
    print("  Visual Assistant — Multi-User Edition")
    print("  Default Camera: External (index 1)")
    print("  Running at: http://localhost:5000")
    print("  Default admin login: admin / admin123")
    print("=" * 60)

    socketio.run(app, host="0.0.0.0", port=5000, debug=False, allow_unsafe_werkzeug=True)
