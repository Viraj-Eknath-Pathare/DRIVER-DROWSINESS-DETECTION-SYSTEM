import threading
import time
import simpleaudio as sa
import numpy as np
from loguru import logger

class DrowsinessAlarm:
    def __init__(self):
        self.is_playing = False
        self._thread = None
        self._stop_event = threading.Event()
        self.sound = None
        
        try:
            # Generate a 1000Hz beep using numpy
            sample_rate = 44100
            duration = 0.5
            frequency = 1000
            t = np.linspace(0, duration, int(sample_rate * duration), False)
            note = np.sin(frequency * t * 2 * np.pi)
            audio = note * (2**15 - 1) / np.max(np.abs(note))
            audio = audio.astype(np.int16)
            self.sound = sa.play_buffer(audio, 1, 2, sample_rate)
            logger.info("DrowsinessAlarm initialized (Audio active)")
        except Exception as e:
            logger.warning(f"Audio device unavailable: {e}. Alarm will be silent on this server.")

    def _alarm_loop(self):
        while not self._stop_event.is_set():
            if self.sound:
                try:
                    self.sound = sa.play_buffer(self.sound_data, 1, 2, 44100)
                except Exception:
                    pass
            time.sleep(0.6)

    def start(self):
        if self.is_playing or self.sound is None:
            return
        self.is_playing = True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._alarm_loop, daemon=True)
        self._thread.start()

    def stop(self):
        if not self.is_playing:
            return
        self.is_playing = False
        self._stop_event.set()
        if self.sound:
            try:
                self.sound.stop()
            except Exception:
                pass