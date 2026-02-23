
import smtplib
import os
import time
import threading
import requests as _requests
from email.mime.multipart import MIMEMultipart
from email.mime.text      import MIMEText
from email.mime.base      import MIMEBase
from email              import encoders
from .utils import get_logger

logger = get_logger("AlertSender")

# ── SMTP auto-detection ───────────────────────────────────────────────────────
SMTP_PROVIDERS = {
    "gmail.com":     ("smtp.gmail.com",     465, "ssl"),
    "yahoo.com":     ("smtp.mail.yahoo.com",465, "ssl"),
    "outlook.com":   ("smtp.office365.com", 587, "tls"),
    "hotmail.com":   ("smtp.office365.com", 587, "tls"),
    "live.com":      ("smtp.office365.com", 587, "tls"),
}

# ── SMS Gateways (Free Email-to-SMS) ──────────────────────────────────────────
SMS_GATEWAYS = {
    # India
    "jio":      "{number}@mms.jio.com",
    "airtel":   "{number}@airtelmobile.com",
    "vi":       "{number}@vtext.com", 
    "bsnl":     "{number}@bsnl.in",
    
    # USA
    "verizon":  "{number}@vtext.com",
    "at&t":     "{number}@txt.att.net",
    "t-mobile": "{number}@tmomail.net",
    "sprint":   "{number}@messaging.sprintpcs.com",
    "boost":    "{number}@sms.myboostmobile.com",
    "cricket":  "{number}@mms.cricketwireless.net",
    "google_fi":"{number}@msg.fi.google.com",
}

def _detect_smtp(email: str):
    """Auto-detect SMTP server from email domain."""
    domain = email.split("@")[-1].lower()
    return SMTP_PROVIDERS.get(domain, ("smtp.gmail.com", 465, "ssl"))


def _reverse_geocode(lat: float, lon: float) -> str:
    """Get human-readable location from lat/lon via OpenStreetMap Nominatim."""
    try:
        url = "https://nominatim.openstreetmap.org/reverse"
        params = {"lat": lat, "lon": lon, "format": "json", "zoom": 14}
        headers = {"User-Agent": "VisualAssistant/1.0 (safety-system)"}
        r = _requests.get(url, params=params, headers=headers, timeout=5)
        data = r.json()
        addr = data.get("address", {})
        parts = []
        for key in ["suburb", "neighbourhood", "town", "city", "district", "state", "country"]:
            if addr.get(key):
                parts.append(addr[key])
        return ", ".join(parts[:4]) if parts else data.get("display_name", f"{lat}, {lon}")
    except Exception as e:
        logger.debug(f"Geocoding failed: {e}")
        return f"{lat}, {lon}"


class AlertSender:
    def __init__(self, config: dict):
        self.cfg = config
        self._last_error = None

    def is_configured(self):
        return bool(
            self.cfg.get("sender_email") and
            self.cfg.get("sender_password") and
            (self.cfg.get("caretaker_email") or self.cfg.get("caretaker_phone"))
        )

    @property
    def last_error(self):
        return self._last_error

    def send_alert(self, incident_label: str, clip_path: str = None, gps_coords: dict = None):
        """Send alert synchronously (Email + SMS if configured)."""
        email_sent = self._send_email(incident_label, clip_path, gps_coords)
        sms_sent   = self._send_sms(incident_label, gps_coords)
        return email_sent or sms_sent

    def send_alert_async(self, incident_label: str, clip_path: str = None, gps_coords: dict = None):
        """Fire-and-forget async alert."""
        threading.Thread(
            target=self.send_alert, args=(incident_label, clip_path, gps_coords), daemon=True
        ).start()

    def _send_sms(self, label: str, gps_coords: dict = None) -> bool:
        """Send short SMS alerts to available phone numbers via Email-to-SMS gateway."""
        carrier = (self.cfg.get("mobile_carrier") or "").lower()
        if not carrier or carrier not in SMS_GATEWAYS:
            return False

        # Target both sender and caretaker if provided
        phones = []
        if self.cfg.get("caretaker_phone"): phones.append(self.cfg.get("caretaker_phone"))
        if self.cfg.get("sender_phone"):    phones.append(self.cfg.get("sender_phone"))
        
        if not phones:
            return False

        name    = self.cfg.get("person_name", "the user")
        ts      = time.strftime("%H:%M")
        
        loc_str = ""
        if gps_coords and gps_coords.get("lat"):
            loc_str = f" Loc: https://maps.google.com/?q={gps_coords['lat']},{gps_coords['lon']}"

        sms_body = f"🚨 FALL ALERT: {name} needs help! Time: {ts}.{loc_str}"
        
        success = False
        for phone in list(set(phones)): # Unique numbers
            gateway = SMS_GATEWAYS[carrier].format(number=phone.replace(" ", "").replace("-", "").replace("+", ""))
            if self._do_smtp_send(
                to=gateway,
                subject=f"ALERT: {name}",
                body=sms_body,
                is_html=False
            ):
                success = True
                logger.info(f"✅ SMS Alert sent to {phone} ({carrier})")
        
        return success

    def _send_email(self, label: str, clip_path: str = None, gps_coords: dict = None) -> bool:
        if not self.cfg.get("caretaker_email"):
            return False

        name      = self.cfg.get("person_name", "the user")
        caretaker = self.cfg.get("caretaker_name", "Caretaker")
        ts        = time.strftime("%d %b %Y at %H:%M:%S")
        to        = self.cfg["caretaker_email"]
        frm       = self.cfg["sender_email"]

        # ── GPS & Location ────────────────────────────────────────────────────
        lat = lon = None
        maps_url      = "#"
        location_name = "Location unavailable"
        gps_plain     = "Location: Not available\n\n"
        gps_html      = '<p style="color:#888;">📍 Location data not available.</p>'

        if gps_coords and gps_coords.get("lat") and gps_coords.get("lon"):
            lat = round(float(gps_coords["lat"]), 6)
            lon = round(float(gps_coords["lon"]), 6)
            maps_url      = f"https://www.google.com/maps?q={lat},{lon}"
            location_name = _reverse_geocode(lat, lon)
            logger.info(f"Alert location: {location_name} ({lat}, {lon})")

            gps_plain = (
                f"📍 Location  : {location_name}\n"
                f"   Latitude  : {lat}\n"
                f"   Longitude : {lon}\n"
                f"   Google Maps: {maps_url}\n\n"
            )
            gps_html = f"""
            <div style="background:#fff8e1;border-left:4px solid #f9a825;padding:14px 18px;margin:16px 0;border-radius:6px;">
              <div style="font-weight:bold;font-size:15px;margin-bottom:6px;">📍 Last Known Location</div>
              <div style="font-size:17px;color:#333;margin-bottom:4px;">{location_name}</div>
              <div style="color:#666;font-size:13px;margin-bottom:12px;">GPS: {lat}, {lon}</div>
              <a href="{maps_url}"
                 style="display:inline-block;background:#1a73e8;color:#fff;padding:9px 18px;
                        border-radius:5px;text-decoration:none;font-weight:bold;font-size:13px;">
                🗺️ Open in Google Maps
              </a>
            </div>"""

        # ── Clip note ─────────────────────────────────────────────────────────
        clip_exists     = clip_path and os.path.exists(clip_path)
        clip_note_plain = (
            "📹 A video clip of the incident is attached to this email."
            if clip_exists else
            "⚠️  No video clip was captured."
        )
        clip_note_html  = (
            '<p style="color:#1a7f37;font-weight:bold;font-size:14px;">'
            '📹 A video clip of the incident is attached to this email.</p>'
            if clip_exists else
            '<p style="color:#999;font-size:13px;">⚠️ No video clip was captured.</p>'
        )

        # ── Email content ─────────────────────────────────────────────────────
        subject = f"🚨 FALL ALERT — {name} needs immediate attention!"

        plain_body = (
            f"Dear {caretaker},\n\n"
            f"🚨 A FALL HAS BEEN DETECTED for {name}.\n\n"
            f"Time of Alert : {ts}\n"
            f"Alert Type    : {label}\n\n"
            f"{gps_plain}"
            f"{clip_note_plain}\n\n"
            f"Please check on {name} immediately.\n\n"
            f"— Visual Assistant Safety System\n"
            f"  Automated Emergency Alert | Do not reply"
        )

        html_body = f"""<!DOCTYPE html>
<html><body style="margin:0;padding:0;background:#f5f5f5;font-family:Arial,sans-serif;">
<div style="max-width:600px;margin:30px auto;border-radius:10px;overflow:hidden;box-shadow:0 4px 16px rgba(0,0,0,.12);">

  <!-- Header -->
  <div style="background:#c62828;padding:24px 28px;">
    <div style="font-size:26px;color:#fff;font-weight:bold;">🚨 Fall Alert</div>
    <div style="color:#ffcdd2;font-size:14px;margin-top:4px;">Automated Emergency Notification</div>
  </div>

  <!-- Body -->
  <div style="background:#fff;padding:24px 28px;">
    <p style="font-size:15px;margin-top:0;">Dear <strong>{caretaker}</strong>,</p>
    <p style="font-size:15px;">
      A <strong style="color:#c62828;">fall has been automatically detected</strong>
      for <strong>{name}</strong>. Please check on them immediately.
    </p>

    <!-- Alert details -->
    <div style="background:#fce4e4;border-left:4px solid #c62828;padding:14px 18px;border-radius:6px;margin:16px 0;">
      <table style="width:100%;border-collapse:collapse;font-size:14px;">
        <tr><td style="color:#555;padding:3px 0;width:130px;">⏰ Time</td>
            <td style="font-weight:bold;">{ts}</td></tr>
        <tr><td style="color:#555;padding:3px 0;">📋 Alert Type</td>
            <td style="font-weight:bold;">{label}</td></tr>
        <tr><td style="color:#555;padding:3px 0;">👤 Person</td>
            <td style="font-weight:bold;">{name}</td></tr>
      </table>
    </div>

    <!-- GPS Location -->
    {gps_html}

    <!-- Clip note -->
    {clip_note_html}

    <hr style="border:none;border-top:1px solid #eee;margin:20px 0;">
    <p style="color:#aaa;font-size:11px;margin:0;">
      This is an automated message from the Visual Assistant Safety System.<br>
      Coordinates: Lat {lat or "N/A"}, Lon {lon or "N/A"} | Do not reply to this email.
    </p>
  </div>
</div>
</body></html>"""

        # ── Build MIME ────────────────────────────────────────────────────────
        outer = MIMEMultipart("mixed")
        outer["From"]    = frm
        outer["To"]      = to
        outer["Subject"] = subject

        alt = MIMEMultipart("alternative")
        alt.attach(MIMEText(plain_body, "plain", "utf-8"))
        alt.attach(MIMEText(html_body,  "html",  "utf-8"))
        outer.attach(alt)

        if clip_exists:
            size_mb = os.path.getsize(clip_path) / (1024 * 1024)
            if size_mb <= 24:
                with open(clip_path, "rb") as f:
                    part = MIMEBase("application", "octet-stream")
                    part.set_payload(f.read())
                encoders.encode_base64(part)
                part.add_header(
                    "Content-Disposition",
                    f'attachment; filename="{os.path.basename(clip_path)}"'
                )
                outer.attach(part)
                logger.info(f"Clip attached: {os.path.basename(clip_path)} ({size_mb:.1f} MB)")
            else:
                logger.warning(f"Clip too large ({size_mb:.1f} MB) — skipping attachment")

        return self._do_smtp_send(to=to, subject=subject, mime=outer)

    def _do_smtp_send(self, to: str, subject: str, body: str = None, is_html: bool = False, mime: MIMEMultipart = None) -> bool:
        """Unified SMTP sender for Email and SMS-via-Gateway."""
        frm       = self.cfg.get("sender_email")
        pwd       = self.cfg.get("sender_password", "").replace(" ", "")
        
        if not frm or not pwd:
            return False

        if mime is None:
            mime = MIMEMultipart()
            mime["From"]    = frm
            mime["To"]      = to
            mime["Subject"] = subject
            mime.attach(MIMEText(body, "html" if is_html else "plain", "utf-8"))

        content = mime.as_string()
        
        smtp_host, smtp_port, mode = _detect_smtp(frm)
        attempts = [
            (smtp_host, smtp_port, mode),
            ("smtp.gmail.com", 465, "ssl"),
            ("smtp.gmail.com", 587, "tls"),
            ("smtp.office365.com", 587, "tls"),
        ]
        seen = set()
        unique_attempts = [a for a in attempts if (k := (a[0], a[1])) not in seen and not seen.add(k)]

        last_exc = None
        for host, port, method in unique_attempts:
            try:
                timeout = 10 
                if method == "ssl":
                    with smtplib.SMTP_SSL(host, port, timeout=timeout) as srv:
                        srv.login(frm, pwd)
                        srv.sendmail(frm, to, content)
                else:
                    with smtplib.SMTP(host, port, timeout=timeout) as srv:
                        srv.ehlo(); srv.starttls(); srv.ehlo()
                        srv.login(frm, pwd)
                        srv.sendmail(frm, to, content)

                logger.info(f"✅ SMTP notification sent to {to} via {host}:{port}")
                return True

            except smtplib.SMTPAuthenticationError:
                self._last_error = f"Authentication failed — check App Password for {frm}"
                logger.error(self._last_error)
                return False

            except Exception as e:
                logger.debug(f"SMTP {host}:{port} failed: {e}")
                last_exc = e
                continue
        
        if last_exc:
            self._last_error = f"All SMTP servers failed for {frm}: {last_exc}"
        else:
            self._last_error = f"All SMTP servers failed for {frm}"
        logger.error(self._last_error)
        return False

