"""
Asynchronous audio alarm module.
Plays a loud siren/beep without blocking the main video processing thread.
"""
import threading
import time
import pygame
from loguru import logger
import os

class DrowsinessAlarm:
    def __init__(self):
        self.is_playing = False
        self._thread = None
        self._stop_event = threading.Event()
        
        # Initialize pygame mixer for audio
        try:
            pygame.mixer.init()
            # Create a synthetic beep sound in memory to avoid needing external MP3s
            self._create_synthetic_beep()
            logger.info("DrowsinessAlarm initialized (Audio active)")
        except Exception as e:
            logger.error(f"Failed to init audio: {e}. Alarm will be silent.")

    def _create_synthetic_beep(self):
        """Generates a raw 1000Hz sine wave so we don't need external files."""
        import array
        import math
        sample_rate = 44100
        duration = 0.5  # seconds
        frequency = 1000  # Hz (very annoying, high pitch)
        
        buf = array.array('h')
        for i in range(int(sample_rate * duration)):
            # Amplitude of 16000 (max is 32767)
            val = int(16000 * math.sin(2 * math.pi * frequency * i / sample_rate))
            buf.append(val)
            buf.append(val) # Stereo channel
        self.sound = pygame.mixer.Sound(buffer=buf)

    def _alarm_loop(self):
        """Loop that plays the sound repeatedly until stopped."""
        while not self._stop_event.is_set():
            try:
                self.sound.play()
                # Wait for the sound to finish (0.5s) plus a tiny gap
                time.sleep(0.6) 
            except Exception:
                break

    def start(self):
        """Start the alarm if it's not already playing."""
        if self.is_playing or not hasattr(self, 'sound'):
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
        if hasattr(self, 'sound'):
            self.sound.stop()
        logger.info("🔕 ALARM STOPPED")