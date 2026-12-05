"""
Asynchronous audio alarm module.
Acts as a safe dummy on headless cloud servers (like Streamlit Cloud) 
to prevent build crashes. 
If you want sound locally, you can add pygame/simpleaudio back 
in requirements.txt and un-comment the audio lines below.
"""
import threading
import time
from loguru import logger

class DrowsinessAlarm:
    def __init__(self):
        self.is_playing = False
        self._thread = None
        self._stop_event = threading.Event()
        logger.info("DrowsinessAlarm initialized (Audio disabled for Cloud compatibility)")

    def _alarm_loop(self):
        """Loop that logs a warning repeatedly until stopped."""
        while not self._stop_event.is_set():
            logger.warning("🚨 ALARM BEEP! (Audio disabled on server)")
            time.sleep(0.5)

    def start(self):
        """Start the alarm if it's not already playing."""
        if self.is_playing:
            return
        self.is_playing = True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._alarm_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the alarm."""
        if not self.is_playing:
            return
        self.is_playing = False
        self._stop_event.set()
        logger.info("🔕 ALARM STOPPED")