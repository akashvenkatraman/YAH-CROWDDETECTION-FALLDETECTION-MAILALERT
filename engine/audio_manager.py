
import queue
import threading
import time
import os
import json
from .utils import get_logger

logger = get_logger("HAMLERC_Audio")

PREFS_FILE = "hamlerc_preferences.json"

class AudioManager:
    """
    HAMLERC Audio Engine — Priority-based speech with gender and speed control.
    Supports persistent preferences and thread-safe TTS initialization.
    """
    def __init__(self):
        self.queue        = queue.PriorityQueue()
        self.running      = True
        self.is_speaking  = False
        self.has_audio    = False
        self._engine      = None
        self._use_gtts    = False
        
        # Default Preferences
        self._volume = 0.8
        self._gender = "female" # male or female
        self._wpm    = 160
        self._muted  = False
        self.last_spoken = ""   # Track last spoken text for UI display
        
        self.load_preferences()
        
        # Start worker - engine will be initialized THERE (required for SAPI5 on Windows)
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def load_preferences(self):
        if os.path.exists(PREFS_FILE):
            try:
                with open(PREFS_FILE, "r") as f:
                    prefs = json.load(f)
                    self._volume = prefs.get("volume", self._volume)
                    self._gender = prefs.get("gender", self._gender)
                    self._wpm    = prefs.get("wpm", self._wpm)
                    self._muted  = prefs.get("muted", self._muted)
                    logger.info(f"Loaded HAMLERC preferences: {self._gender}, {self._wpm}wpm")
            except Exception as e:
                logger.error(f"Failed to load preferences: {e}")

    def save_preferences(self):
        try:
            with open(PREFS_FILE, "w") as f:
                json.dump({
                    "volume": self._volume,
                    "gender": self._gender,
                    "wpm": self._wpm,
                    "muted": self._muted
                }, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save preferences: {e}")

    def add_message(self, text, priority=2, volume=None):
        """
        Add a message to the HAMLERC speech queue.
        priority: 0=CRITICAL, 1=URGENT/WARNING, 2=INFO/SCHEDULED
        """
        if self._muted and priority > 0: return 
        self.queue.put((priority, time.time(), text, volume))

    def stop(self):
        self.running = False
        self.save_preferences()

    def set_volume(self, val):
        self._volume = max(0.0, min(1.0, val))
        self.save_preferences()
        if self._engine:
            try: self._engine.setProperty('volume', self._volume)
            except: pass

    def set_gender(self, gender):
        if gender and gender.lower() in ["male", "female"]:
            self._gender = gender.lower()
            self.save_preferences()
            logger.info(f"HAMLERC voice gender set to {self._gender}")

    def set_speed(self, wpm):
        self._wpm = max(50, min(400, wpm))
        self.save_preferences()
        logger.info(f"HAMLERC speech rate set to {self._wpm} wpm")

    def toggle_mute(self):
        self._muted = not self._muted
        self.save_preferences()
        return self._muted

    def _init_engine(self):
        """Initialize the TTS engine in the worker thread (required for SAPI5 COM on Windows)."""
        try:
            # Windows COM must be initialized in the thread that uses it
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except ImportError:
                pass  # Not Windows or no pythoncom — that's fine

            import pyttsx3
            self._engine = pyttsx3.init()
            self._apply_settings()
            self.has_audio = True
            logger.info(f"HAMLERC Voice Engine (pyttsx3) ready. Gender: {self._gender}, Volume: {self._volume}, WPM: {self._wpm}")
            return True
        except Exception as e:
            logger.error(f"pyttsx3 init failed: {e}")
            self._engine = None
            try:
                import pygame.mixer
                pygame.mixer.init()
                self._use_gtts = True
                self.has_audio = True
                logger.info("HAMLERC Voice Engine fallback to gTTS ready.")
                return True
            except Exception as e2:
                logger.error(f"Audio fallback failed: {e2}")
                return False

    def _apply_settings(self):
        if not self._engine: return
        try:
            self._engine.setProperty('rate', self._wpm)
            self._engine.setProperty('volume', self._volume)

            voices = self._engine.getProperty('voices')
            if not voices:
                logger.warning("No TTS voices found on this system.")
                return

            selected = None
            target_gender = self._gender.lower()

            # Strategy 1: match voice name/id keywords
            gender_keywords = {
                "female": ["zira", "helena", "hazel", "susan", "female", "woman", "girl"],
                "male":   ["david", "george", "mark", "male", "man", "guy"]
            }
            keywords = gender_keywords.get(target_gender, [])
            for v in voices:
                v_str = (v.name + " " + v.id).lower()
                if any(k in v_str for k in keywords):
                    selected = v
                    break

            # Strategy 2: index-based fallback (0=male, 1=female on most Windows installs)
            if selected is None:
                idx = 1 if target_gender == "female" else 0
                selected = voices[idx] if idx < len(voices) else voices[0]

            self._engine.setProperty('voice', selected.id)
            logger.debug(f"Voice set to: {selected.name} ({target_gender})")
        except Exception as e:
            logger.error(f"Failed to apply engine settings: {e}")

    def _run(self):
        self._init_engine()
        while self.running:
            try:
                priority, ts, text, msg_volume = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if not self.has_audio:
                continue

            self.is_speaking = True
            try:
                # Refresh settings in case they changed via main thread
                self._apply_settings()

                if msg_volume is not None:
                    orig_vol = self._volume
                    if self._engine:
                        self._engine.setProperty('volume', msg_volume)
                    self._speak(text)
                    if self._engine:
                        self._engine.setProperty('volume', orig_vol)
                else:
                    self._speak(text)

                # Update last spoken for UI
                self.last_spoken = text
                logger.debug(f"HAMLERC spoke: {text[:60]}..." if len(text) > 60 else f"HAMLERC spoke: {text}")

            except Exception as e:
                logger.error(f"HAMLERC Speech failed: {e}")
                self._init_engine()  # Recovery attempt

            self.is_speaking = False
            self.queue.task_done()

    def _speak(self, text):
        if self._engine:
            try:
                self._engine.say(text)
                self._engine.runAndWait()
                return
            except Exception as e:
                logger.error(f"pyttsx3 speak error: {e}")
                raise e # To be caught by _run for re-init
        
        if self._use_gtts:
            try:
                import tempfile, os
                from gtts import gTTS
                import pygame.mixer
                tts = gTTS(text=text, lang='en')
                with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as f:
                    temp_filename = f.name
                tts.save(temp_filename)
                pygame.mixer.music.load(temp_filename)
                pygame.mixer.music.set_volume(self._volume)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
                pygame.mixer.music.unload()
                os.remove(temp_filename)
            except Exception as e:
                logger.error(f"gTTS error: {e}")
