import threading
import time
import pygame
from loguru import logger

class DrowsinessAlarm:
    def __init__(self):
        self.is_playing = False
        self._thread = None
        self._stop_event = threading.Event()
        self.sound = None
        
        # Initialize pygame mixer for audio safely
        try:
            pygame.mixer.init()
            self._create_synthetic_beep()
            logger.info("DrowsinessAlarm initialized (Audio active)")
        except Exception as e:
            logger.warning(f"Audio device unavailable: {e}. Alarm will be silent on this server.")

    def _create_synthetic_beep(self):
        """Generates a raw 1000Hz sine wave so we don't need external files."""
        import array
        import math
        sample_rate = 44100
        duration = 0.5  # seconds
        frequency = 1000  # Hz
        
        buf = array.array('h')
        for i in range(int(sample_rate * duration)):
            val = int(16000 * math.sin(2 * math.pi * frequency * i / sample_rate))
            buf.append(val)
            buf.append(val)
        self.sound = pygame.mixer.Sound(buffer=buf)

    def _alarm_loop(self):
        """Loop that plays the sound repeatedly until stopped."""
        while not self._stop_event.is_set():
            if self.sound:
                try:
                    self.sound.play()
                except Exception:
                    pass
            time.sleep(0.6) 

    def start(self):
        """Start the alarm if it's not already playing."""
        if self.is_playing or self.sound is None: # Graceful skip if no sound
            return
        self.is_playing = True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._alarm_loop, daemon=True)
        self._thread.start()
        logger.warning("🚨 ALARM STARTED")

    def stop(self):
        """Stop the alarm."""
        if not self.is_playing:
            return
        self.is_playing = False
        self._stop_event.set()
        if self.sound:
            try:
                self.sound.stop()
            except Exception:
                pass
        logger.info("🔕 ALARM STOPPED")