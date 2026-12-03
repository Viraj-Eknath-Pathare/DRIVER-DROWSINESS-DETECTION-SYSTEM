"""
Temporal logic for drowsiness state machine.

Tracks EAR / MAR / head-pose over time and detects sustained drowsiness.
Fixes the bug where `state` stayed `ALERT` even when EAR was very low,
by ensuring counters increment correctly and thresholds are validated.

States:
    ALERT       -> normal driving
    DROWSY      -> sustained closed eyes / yawning / head tilt
    MICROSLEEP  -> eyes closed for 2x the drowsy threshold
    UNKNOWN     -> no data yet
"""
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
from loguru import logger


class DrowsinessState(Enum):
    ALERT = "ALERT"
    DROWSY = "DROWSY"
    MICROSLEEP = "MICROSLEEP"
    UNKNOWN = "UNKNOWN"


@dataclass
class LogicConfig:
    """Configuration for drowsiness logic."""
    ear_threshold: float = 0.25
    ear_consec_frames: int = 15       # ~0.5 s at 30 fps
    mar_threshold: float = 0.60
    mar_consec_frames: int = 20
    head_tilt_threshold: float = 0.35
    head_tilt_frames: int = 30
    window_size: int = 90              # 3 s at 30 fps

    def validate(self):
        if self.ear_consec_frames <= 0:
            raise ValueError("ear_consec_frames must be > 0")
        if self.mar_consec_frames <= 0:
            raise ValueError("mar_consec_frames must be > 0")
        if self.head_tilt_frames <= 0:
            raise ValueError("head_tilt_frames must be > 0")
        if not (0.0 < self.ear_threshold < 1.0):
            raise ValueError("ear_threshold must be in (0, 1)")
        if not (0.0 < self.mar_threshold < 2.0):
            raise ValueError("mar_threshold must be in (0, 2)")


class DrowsinessLogic:
    """
    Sliding-window temporal state machine.

    Every call to update() increments counters when a signal crosses its
    threshold; when a counter reaches its configured limit, the state flips
    to DROWSY (or MICROSLEEP for eyes-closed-at-2x).
    """

    def __init__(self, config: Optional[LogicConfig] = None):
        self.config = config or LogicConfig()
        self.config.validate()

        self.ear_history = deque(maxlen=self.config.window_size)
        self.mar_history = deque(maxlen=self.config.window_size)
        self.pitch_history = deque(maxlen=self.config.window_size)
        self.yaw_history = deque(maxlen=self.config.window_size)

        self.ear_below_count = 0
        self.mar_above_count = 0
        self.head_tilt_count = 0
        self.frame_count = 0

        self.state = DrowsinessState.ALERT
        logger.info(
            f"DrowsinessLogic initialized "
            f"(ear<{self.config.ear_threshold} for {self.config.ear_consec_frames} frames => DROWSY)"
        )

    # ---------------- Core update ----------------

    def update(self, ear: float, mar: float, head_pose: dict) -> DrowsinessState:
        """Update state with one frame's signals. Returns current state."""
        try:
            ear = float(ear)
        except (TypeError, ValueError):
            ear = 1.0
        try:
            mar = float(mar)
        except (TypeError, ValueError):
            mar = 0.0
        head_pose = head_pose or {}
        pitch = float(head_pose.get("pitch", 0.0) or 0.0)
        yaw = float(head_pose.get("yaw", 0.0) or 0.0)

        self.frame_count += 1
        self.ear_history.append(ear)
        self.mar_history.append(mar)
        self.pitch_history.append(pitch)
        self.yaw_history.append(yaw)

        # ---- Increment or reset counters ----
        if ear < self.config.ear_threshold:
            self.ear_below_count += 1
        else:
            self.ear_below_count = 0

        if mar > self.config.mar_threshold:
            self.mar_above_count += 1
        else:
            self.mar_above_count = 0

        if (abs(pitch) > self.config.head_tilt_threshold
                or abs(yaw) > self.config.head_tilt_threshold):
            self.head_tilt_count += 1
        else:
            self.head_tilt_count = 0

        # ---- Determine state (priority: MICROSLEEP > DROWSY > ALERT) ----
        if self.ear_below_count >= self.config.ear_consec_frames * 2:
            self.state = DrowsinessState.MICROSLEEP
        elif (self.ear_below_count >= self.config.ear_consec_frames
              or self.mar_above_count >= self.config.mar_consec_frames
              or self.head_tilt_count >= self.config.head_tilt_frames):
            self.state = DrowsinessState.DROWSY
        else:
            self.state = DrowsinessState.ALERT

        return self.state

    # ---------------- Introspection ----------------

    def get_statistics(self) -> dict:
        if not self.ear_history:
            return {
                "state": self.state.value,
                "frame_count": self.frame_count,
            }
        return {
            "state": self.state.value,
            "frame_count": self.frame_count,
            "ear_mean": sum(self.ear_history) / len(self.ear_history),
            "ear_min": min(self.ear_history),
            "mar_mean": sum(self.mar_history) / len(self.mar_history),
            "mar_max": max(self.mar_history),
            "pitch_mean": sum(self.pitch_history) / len(self.pitch_history),
            "yaw_mean": sum(self.yaw_history) / len(self.yaw_history),
            "ear_below_count": self.ear_below_count,
            "mar_above_count": self.mar_above_count,
            "head_tilt_count": self.head_tilt_count,
        }

    def reset(self):
        self.ear_history.clear()
        self.mar_history.clear()
        self.pitch_history.clear()
        self.yaw_history.clear()
        self.ear_below_count = 0
        self.mar_above_count = 0
        self.head_tilt_count = 0
        self.frame_count = 0
        self.state = DrowsinessState.ALERT
        logger.info("DrowsinessLogic reset")


# ---------------- Self-test ----------------
if __name__ == "__main__":
    # Verify the bug is fixed: repeated low EAR must flip to DROWSY
    l = DrowsinessLogic(LogicConfig(
        ear_threshold=0.25, ear_consec_frames=3,
        mar_threshold=0.60, mar_consec_frames=3,
        head_tilt_threshold=0.35, head_tilt_frames=3,
    ))
    print("Driving 5 frames with ear=0.09 (should flip to DROWSY):")
    for i in range(6):
        state = l.update(ear=0.09, mar=0.10, head_pose={"pitch": 0, "yaw": 0})
        print(f"  frame {i+1}: {state.value}")

    # 2x threshold => MICROSLEEP
    print("\nContinue 10 more frames with ear=0.09 (should flip to MICROSLEEP):")
    for i in range(10):
        state = l.update(ear=0.09, mar=0.10, head_pose={"pitch": 0, "yaw": 0})
        if state == DrowsinessState.MICROSLEEP:
            print(f"  frame {i+7}: {state.value}  <-- MICROSLEEP")
            break

    # Recovery
    print("\nRecovery: ear=0.30 for 3 frames (should return to ALERT):")
    for i in range(3):
        state = l.update(ear=0.30, mar=0.10, head_pose={"pitch": 0, "yaw": 0})
        print(f"  frame {i+1}: {state.value}")