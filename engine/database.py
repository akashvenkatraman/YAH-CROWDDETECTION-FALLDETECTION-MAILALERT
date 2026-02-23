"""
engine/database.py — Supabase (PostgREST) database for multi-user Visual Assistant
Uses direct REST API calls — no supabase-py dependency issues.
"""
import requests
from werkzeug.security import generate_password_hash, check_password_hash
import os
from .utils import get_logger

logger = get_logger("Database")

# ── Supabase connection ────────────────────────────────────────────────────────
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
REST_URL     = f"{SUPABASE_URL}/rest/v1" if SUPABASE_URL else None
STORAGE_URL  = f"{SUPABASE_URL}/storage/v1" if SUPABASE_URL else None

HEADERS = {
    "apikey": SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type": "application/json",
    "Prefer": "return=representation",
}


def _get(table, params=None):
    """GET from PostgREST."""
    r = requests.get(f"{REST_URL}/{table}", headers=HEADERS, params=params or {}, timeout=10)
    r.raise_for_status()
    return r.json()


def _post(table, data):
    """INSERT into PostgREST."""
    r = requests.post(f"{REST_URL}/{table}", headers=HEADERS, json=data, timeout=10)
    if r.status_code >= 400:
        logger.error(f"POST {table} failed: {r.status_code} - {r.text}")
    r.raise_for_status()
    return r.json()


def _patch(table, data, params):
    """UPDATE via PostgREST."""
    r = requests.patch(f"{REST_URL}/{table}", headers=HEADERS, json=data, params=params, timeout=10)
    if r.status_code >= 400:
        logger.error(f"PATCH {table} failed: {r.status_code} - {r.text}")
    r.raise_for_status()
    return r.json()


# ── Init ───────────────────────────────────────────────────────────────────────

def init_db():
    """Verify Supabase connection and tables exist."""
    try:
        result = _get("va_users", {"select": "id", "limit": "1"})
        logger.info("Supabase connection verified ✓ (va_users table exists)")
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            logger.error("Table 'va_users' not found in Supabase!")
            logger.error("Run the SQL in setup_supabase.py via Supabase Dashboard → SQL Editor")
        else:
            logger.error(f"Supabase error: {e}")
        raise
    except Exception as e:
        logger.error(f"Supabase connection failed: {e}")
        raise

    try:
        _get("va_caretaker_config", {"select": "id", "limit": "1"})
        logger.info("Supabase table va_caretaker_config verified ✓")
    except Exception as e:
        logger.error("Table 'va_caretaker_config' missing! Run the SQL in setup_supabase.py")

    try:
        _get("va_telemetry", {"select": "id", "limit": "1"})
        logger.info("Supabase table va_telemetry verified ✓")
    except Exception:
        logger.warning("Table 'va_telemetry' missing! Alert: Some telemetry logging may fail.")


# ── User operations ────────────────────────────────────────────────────────────

def create_user(username: str, password: str, full_name: str = "") -> int | None:
    """Create a new user. Returns user id or None if username exists."""
    try:
        result = _post("va_users", {
            "username": username.strip().lower(),
            "password_hash": generate_password_hash(password),
            "full_name": full_name.strip(),
        })

        if result and len(result) > 0:
            user_id = result[0]["id"]
            # Create empty caretaker config for the new user
            _post("va_caretaker_config", {
                "user_id": user_id,
                "camera_source": "0",
            })
            logger.info(f"Created user '{username}' (id={user_id})")
            return user_id
        return None
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 409 or "duplicate" in str(e).lower():
            logger.warning(f"Username '{username}' already exists")
        else:
            logger.error(f"Failed to create user: {e}")
        return None
    except Exception as e:
        logger.error(f"Failed to create user: {e}")
        return None


def verify_user(username: str, password: str) -> dict | None:
    """Verify credentials. Returns user dict or None."""
    try:
        result = _get("va_users", {
            "select": "*",
            "username": f"eq.{username.strip().lower()}",
        })

        if result and len(result) > 0:
            user = result[0]
            if check_password_hash(user["password_hash"], password):
                return user
        return None
    except Exception as e:
        logger.error(f"Login error: {e}")
        return None


def get_user_by_id(user_id: int) -> dict | None:
    """Get user by ID."""
    try:
        result = _get("va_users", {
            "select": "*",
            "id": f"eq.{user_id}",
        })
        if result and len(result) > 0:
            return result[0]
        return None
    except Exception as e:
        logger.error(f"Get user error: {e}")
        return None


# ── Caretaker config operations ───────────────────────────────────────────────

def get_user_config(user_id: int) -> dict:
    """Get caretaker config for a user."""
    try:
        result = _get("va_caretaker_config", {
            "select": "*",
            "user_id": f"eq.{user_id}",
        })
        if result and len(result) > 0:
            return result[0]
    except Exception as e:
        logger.error(f"Get config error: {e}")

    return {
        "sender_email": "", "sender_password": "",
        "caretaker_email": "", "caretaker_name": "",
        "caretaker_id": "", "person_name": "", 
        "sender_phone": "", "caretaker_phone": "",
        "mobile_carrier": "",
        "camera_source": "0",
        "fall_detected": False, "impact_detected": False, "gyro": False,
        "severity_level": "low", "alert_sent": False, "secondary_caretaker_email": "", "event_log": []
    }


def save_user_config(user_id: int, config: dict):
    """Save/update caretaker config for a user."""
    try:
        existing = _get("va_caretaker_config", {
            "select": "id",
            "user_id": f"eq.{user_id}",
        })

        data = {
            "user_id": user_id,
            "sender_email": config.get("sender_email", ""),
            "sender_password": config.get("sender_password", ""),
            "caretaker_email": config.get("caretaker_email", ""),
            "caretaker_name": config.get("caretaker_name", ""),
            "caretaker_id": config.get("caretaker_id", ""),
            "person_name": config.get("person_name", ""),
            "sender_phone": config.get("sender_phone", ""),
            "caretaker_phone": config.get("caretaker_phone", ""),
            "mobile_carrier": config.get("mobile_carrier", ""),
            "camera_source": config.get("camera_source", "0"),
        }

        if existing and len(existing) > 0:
            _patch("va_caretaker_config", data, {"user_id": f"eq.{user_id}"})
        else:
            _post("va_caretaker_config", data)

        logger.info(f"Config saved for user_id={user_id}")
    except Exception as e:
        logger.error(f"Save config error: {e}")


# ── Incident operations ───────────────────────────────────────────────────────

def save_incident(user_id: int, time_label: str, label: str, clip_name: str, status: str, video_url: str = None):
    """Save an incident by appending to the incidents JSONB array in caretaker_config."""
    try:
        # 1. Fetch existing incidents
        config = get_user_config(user_id)
        incidents = config.get("incidents")
        if not isinstance(incidents, list):
            incidents = []
            
        # 2. Append new incident
        import datetime
        incidents.append({
            "time_label": time_label,
            "label": label,
            "clip_name": clip_name,
            "status": status,
            "video_url": video_url,
            "created_at": datetime.datetime.now().isoformat()
        })
        
        # 3. Update the config table
        _patch("va_caretaker_config", {"incidents": incidents}, {"user_id": f"eq.{user_id}"})
        logger.info(f"Incident saved to consolidated table for user_id={user_id}")
    except Exception as e:
        logger.error(f"Save incident error: {e}")


def get_incidents(user_id: int, limit: int = 50) -> list:
    """Get incidents from the consolidated caretaker_config table."""
    try:
        # Fetch for this user
        config = get_user_config(user_id)
        incidents = config.get("incidents", [])
        
        try:
            # If user is a caretaker, fetch for others too
            caretaker_for = _get("va_caretaker_config", {
                "select": "incidents",
                "caretaker_id": f"eq.{user_id}",
            })
        except Exception as e:
            logger.debug(f"Caretaker incident fetch skipped (likely missing column): {e}")
            caretaker_for = []
        
        all_incidents = incidents
        if caretaker_for:
            for other in caretaker_for:
                all_incidents.extend(other.get("incidents", []))
                
        # Sort by creation (latest first) and limit
        # Note: Since we store in JSON, we sort in Python
        all_incidents.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return all_incidents[:limit]
    except Exception as e:
        logger.error(f"Get incidents error: {e}")
        return []


# ── Haptic Feedback operations ────────────────────────────────────────────────

def update_haptic_feedback(user_id: int, left: int, right: int, distance: float):
    """Update haptic feedback sensor values in the consolidated caretaker_config table."""
    try:
        data = {
            "left": left,
            "right": right,
            "distance": round(float(distance), 2),
            "haptic_updated": "now()"
        }
        _patch("va_caretaker_config", data, {"user_id": f"eq.{user_id}"})
        logger.debug(f"Haptic feedback updated for user_id={user_id}: L={left}, R={right}, D={distance}")
    except Exception as e:
        # Silently ignore — haptic columns may not exist in all Supabase setups
        logger.debug(f"Haptic feedback skipped (columns may not exist): {e}")

# ── AntiGravity Health & Impact operations ─────────────────────────────────────

def update_health_status(user_id: int, fall: bool = None, impact: bool = None, severity: str = None, gyro: bool = None):
    """Update fall/impact/gyro status in the database."""
    try:
        data = {}
        if fall is not None:   data["fall_detected"] = fall
        if impact is not None: data["impact_detected"] = impact
        if severity is not None: data["severity_level"] = severity
        if gyro is not None: data["gyro"] = gyro
        
        if data:
            try:
                _patch("va_caretaker_config", data, {"user_id": f"eq.{user_id}"})
                logger.info(f"Health status updated for user_id={user_id}: {data}")
            except Exception as e:
                # Silently ignore schema mismatches, but log for diagnostics
                logger.debug(f"Health update skipped (missing columns): {e}")
            
            # Sink to health_logs analytics table if it's a critical event
            if fall or impact or gyro:
                analytics_data = {
                    "fall_detected": (fall or gyro or False),
                    "heart_rate": 0,
                    "spo2": 0,
                    "body_temperature": 0.0,
                    "created_at": "now()"
                }
                try:
                    _post("health_logs", analytics_data)
                    logger.info(f"Health event exported to analytics table (health_logs)")
                except Exception as e:
                    logger.error(f"Failed to export health event: {e}")
    except Exception as e:
        logger.error(f"Update health status error: {e}")


def reset_health_alerts(user_id: int):
    """Reset fall/impact/gyro alerts after they've been handled/emailed."""
    try:
        data = {
            "fall_detected": False,
            "impact_detected": False,
            "gyro": False,
            "alert_sent": False,
            "severity_level": "low"
        }
        _patch("va_caretaker_config", data, {"user_id": f"eq.{user_id}"})
        logger.info(f"Health alerts reset for user_id={user_id}")
    except Exception as e:
        logger.error(f"Reset health alerts error: {e}")


def log_event(user_id: int, event_type: str, severity: str, confidence: float, details: dict = None):
    """Append an event to the persistent event_log in Supabase."""
    try:
        import datetime
        config = get_user_config(user_id)
        logs = config.get("event_log")
        if not isinstance(logs, list): logs = []
        
        new_event = {
            "timestamp": datetime.datetime.now().isoformat(),
            "type": event_type,
            "severity": severity,
            "confidence": round(confidence, 2),
            "details": details or {}
        }
        logs.append(new_event)
        
        # Keep last 100 events
        if len(logs) > 100: logs = logs[-100:]
        
        _patch("va_caretaker_config", {"event_log": logs}, {"user_id": f"eq.{user_id}"})
        logger.info(f"Event logged for user_id={user_id}: {event_type} ({severity})")
    except Exception as e:
        logger.error(f"Log event error: {e}")


def migrate_json_config(json_path: str, username: str = "admin", password: str = "admin123"):
    """Migrate old caretaker_config.json into the first Supabase user."""
    import json
    import os

    if not os.path.exists(json_path):
        return

    try:
        with open(json_path) as f:
            old = json.load(f)
    except Exception:
        return

    # Check if any users exist already
    try:
        result = _get("va_users", {"select": "id", "limit": "1"})
        if result and len(result) > 0:
            return  # users already exist
    except Exception:
        pass

    user_id = create_user(username, password, old.get("person_name", "Admin"))
    if user_id:
        save_user_config(user_id, {
            "sender_email": old.get("sender_email", ""),
            "sender_password": old.get("sender_password", ""),
            "caretaker_email": old.get("caretaker_email", ""),
            "person_name": old.get("person_name", ""),
            "camera_source": "0",
        })

# ── Health Logs operations ───────────────────────────────────────────────────

def get_latest_health_logs(limit: int = 5) -> list:
    """Fetch the latest health logs, including fall detected column."""
    try:
        # Sort by created_at descending (newest first)
        result = _get("health_logs", {
            "select": "*",
            "order": "created_at.desc",
            "limit": str(limit)
        })
        return result
    except Exception as e:
        logger.error(f"Get health logs error: {e}")
        return []

# ── Model Telemetry operations ────────────────────────────────────────────────

def log_model_frame(user_id: int, person_count: int, zone_status: str, details: dict = None):
    """Log real-time model detection state to va_model_logs table."""
    try:
        data = {
            "user_id": user_id,
            "person_count": person_count,
            "zone_status": zone_status,
            "details": details or {},
            "created_at": "now()"
        }
        _post("va_model_logs", data)
    except Exception as e:
        # Silent fail for high-frequency logs to avoid spamming console
        pass

def log_telemetry(user_id: int, person_count: int, risk_level: str, lat: float, lon: float, 
                  fall_detected: bool = False, danger_type: str = "None", danger_details: dict = None):
    """Log real-time telemetry from the visual assistant to va_telemetry table."""
    try:
        data = {
            "user_id": user_id,
            "person_count": person_count,
            "risk_level": risk_level,
            "danger_type": danger_type,
            "danger_details": danger_details or {},
            "lat": round(float(lat), 6),
            "lon": round(float(lon), 6),
            "fall_detected": fall_detected,
            "created_at": "now()"
        }
        _post("va_telemetry", data)
    except Exception as e:
        # Silent fail for high-frequency logs to avoid spamming console
        pass


def log_traffic(user_id: int, person_count: int, crowd_level: str):
    """Log crowd traffic data to va_tan table."""
    try:
        data = {
            "user_id": user_id,
            "person_count": person_count,
            "crowd_level": crowd_level,
            "created_at": "now()"
        }
        _post("va_tan", data)
    except Exception:
        pass


def log_warning(user_id: int, event_type: str, severity: str, details: dict = None):
    """Log a safety warning to va_wan table."""
    try:
        data = {
            "user_id": user_id,
            "event_type": event_type,
            "severity": severity,
            "details": details or {},
            "created_at": "now()"
        }
        _post("va_wan", data)
    except Exception:
        pass


def update_daily_summary(user_id: int, people_inc: int = 0, warning_inc: int = 0):
    """Increment daily summary stats in va_som table."""
    try:
        today = time.strftime("%Y-%m-%d")
        # Check if record for today exists
        params = {"user_id": f"eq.{user_id}", "date": f"eq.{today}"}
        r = _get("va_som", params=params)
        
        if r and len(r) > 0:
            row = r[0]
            new_people = (row.get("total_people") or 0) + people_inc
            new_warns  = (row.get("total_warnings") or 0) + warning_inc
            # Simple safety score: 100 - (warnings * 2) - min(traffic/10, 20)
            score = max(0, 100 - (new_warns * 2) - min(new_people // 10, 20))
            
            _patch("va_som", {
                "total_people": new_people,
                "total_warnings": new_warns,
                "safety_score": round(score, 1)
            }, params)
        else:
            # Create new row for today
            _post("va_som", {
                "user_id": user_id,
                "date": today,
                "total_people": people_inc,
                "total_warnings": warning_inc,
                "safety_score": 100.0
            })
    except Exception:
        pass


def update_gps_location(user_id: int, lat: float, lon: float):
    """Update the latest GPS coordinates for a user in va_caretaker_config."""
    try:
        data = {
            "last_lat": round(float(lat), 6),
            "last_lon": round(float(lon), 6),
            "gps_updated": "now()"
        }
        _patch("va_caretaker_config", data, {"user_id": f"eq.{user_id}"})
        logger.debug(f"GPS updated for user {user_id}: {lat}, {lon}")
    except Exception as e:
        logger.error(f"Failed to update GPS: {e}")


def get_latest_gps(user_id: int) -> dict:
    """Fetch latest GPS coordinates from current user config or logs."""
    try:
        cfg = get_user_config(user_id)
        return {
            "lat": cfg.get("last_lat", 12.99031),
            "lon": cfg.get("last_lon", 80.24892),
            "timestamp": cfg.get("gps_updated", "N/A")
        }
    except Exception:
        return {"lat": 12.99031, "lon": 80.24892, "timestamp": "N/A"}


def upload_incident_video(file_path: str) -> str | None:
    """Upload an incident video to Supabase Storage bucket 'incidents'."""
    import os
    try:
        if not os.path.exists(file_path):
            return None
            
        filename = os.path.basename(file_path)
        # Endpoint: /object/{bucket}/{path}
        url = f"{STORAGE_URL}/object/incidents/{filename}"
        
        headers = {
            "apikey": SUPABASE_KEY,
            "Authorization": f"Bearer {SUPABASE_KEY}",
            "Content-Type": "video/mp4",
        }
        
        with open(file_path, "rb") as f:
            data = f.read()
            
        r = requests.post(url, headers=headers, data=data, timeout=30)
        if r.status_code in [200, 201]:
            # Standard public URL format: {URL}/storage/v1/object/public/{bucket}/{path}
            public_url = f"{STORAGE_URL}/object/public/incidents/{filename}"
            logger.info(f"Video uploaded to Supabase Storage: {public_url}")
            return public_url
        else:
            logger.error(f"Failed to upload video: {r.status_code} - {r.text}")
            return None
    except Exception as e:
        logger.error(f"Upload error: {e}")
        return None
