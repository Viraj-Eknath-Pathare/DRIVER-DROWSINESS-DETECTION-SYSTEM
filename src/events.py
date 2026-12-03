"""
Event detection module for Driver Drowsiness Detection System.

Backwards-compatible:
- Event type can be passed as a string, an EventType enum, or a
  legacy keyword (type=..., event_type=..., name=...).
- Positional construction still works: Event(EventType.YAWN, ts, sev)
  or Event("YAWN", ts, sev).
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Any, Union
from loguru import logger


class EventType(Enum):
    EYE_CLOSURE = "EYE_CLOSURE"
    PROLONGED_EYE_CLOSURE = "PROLONGED_EYE_CLOSURE"
    YAWN = "YAWN"
    HEAD_NOD = "HEAD_NOD"
    DISTRACTION = "DISTRACTION"
    NO_FACE = "NO_FACE"

    @classmethod
    def from_any(cls, value: Union["EventType", str]) -> "EventType":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            key = value.strip().upper()
            # allow both "YAWN" and "EventType.YAWN"
            if key.startswith("EVENTTYPE."):
                key = key.split(".", 1)[1]
            if key in cls.__members__:
                return cls[key]
            for member in cls:
                if member.value.upper() == key:
                    return member
        raise ValueError(f"Unknown event type: {value!r}")


@dataclass
class Event:
    """
    A single detected drowsiness event.

    Compatible construction styles:
        Event("YAWN")
        Event(EventType.YAWN)
        Event(EventType.YAWN, 1.2, 0.8, {"mar": 0.9})
        Event(type="YAWN", timestamp=1.2)
        Event(event_type="YAWN", severity=0.8)
        Event(name="YAWN")
    """
    type: EventType = EventType.EYE_CLOSURE
    timestamp: float = 0.0
    severity: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __init__(self, *args, **kwargs):
        # --- Resolve type from args/kwargs ---
        type_value = None
        remaining_args = list(args)

        # kwargs aliases
        for alias in ("event_type", "name", "kind"):
            if alias in kwargs and "type" not in kwargs:
                kwargs["type"] = kwargs.pop(alias)

        if "type" in kwargs:
            type_value = kwargs.pop("type")

        # Positional: first arg is type if it's a str/enum
        if type_value is None and remaining_args:
            first = remaining_args[0]
            if isinstance(first, (str, EventType)):
                type_value = remaining_args.pop(0)

        # Default
        if type_value is None:
            type_value = EventType.EYE_CLOSURE

        self.type = EventType.from_any(type_value)

        # --- Remaining positional: timestamp, severity, metadata ---
        self.timestamp = float(remaining_args.pop(0)) if remaining_args else float(kwargs.pop("timestamp", 0.0))
        self.severity = float(remaining_args.pop(0)) if remaining_args else float(kwargs.pop("severity", 0.5))
        self.metadata = (
            remaining_args.pop(0) if remaining_args
            else kwargs.pop("metadata", {}) or {}
        )

        # Ignore any leftover kwargs silently (forward-compat)
        if kwargs:
            logger.debug(f"Event ignored extra kwargs: {list(kwargs.keys())}")

    def to_dict(self) -> dict:
        return {
            "type": self.type.value,
            "timestamp": self.timestamp,
            "severity": self.severity,
            "metadata": self.metadata,
        }

    # Convenience so legacy code comparing `e == "YAWN"` still works
    def __eq__(self, other):
        if isinstance(other, str):
            try:
                return self.type == EventType.from_any(other)
            except ValueError:
                return False
        if isinstance(other, EventType):
            return self.type == other
        if isinstance(other, Event):
            return (
                self.type == other.type
                and self.timestamp == other.timestamp
                and self.severity == other.severity
            )
        return NotImplemented

    def __hash__(self):
        return hash((self.type, self.timestamp, self.severity))

    def __str__(self):
        return self.type.value


class EventDetector:
    """Detects drowsiness events from a single frame's detection output."""

    EAR_CLOSED = 0.22
    EAR_PROLONGED = 0.18
    MAR_YAWN = 0.60
    HEAD_PITCH_TILT = 0.35
    HEAD_YAW_TILT = 0.40

    def __init__(self, **kwargs):
        for key, val in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, val)
        logger.info("EventDetector initialized")

    def detect(self, detection: Dict[str, Any]) -> List[Event]:
        events: List[Event] = []

        if not detection or not detection.get("face_detected", False):
            events.append(Event(EventType.NO_FACE, severity=0.3))
            return events

        ear = float(detection.get("ear", 1.0))
        mar = float(detection.get("mar", 0.0))
        head_pose = detection.get("head_pose", {}) or {}
        pitch = float(head_pose.get("pitch", 0.0))
        yaw = float(head_pose.get("yaw", 0.0))

        if ear < self.EAR_PROLONGED:
            events.append(Event(
                EventType.PROLONGED_EYE_CLOSURE,
                severity=min(1.0, (self.EAR_CLOSED - ear) / self.EAR_CLOSED + 0.5),
                metadata={"ear": ear},
            ))
        elif ear < self.EAR_CLOSED:
            events.append(Event(EventType.EYE_CLOSURE, severity=0.6, metadata={"ear": ear}))

        if mar > self.MAR_YAWN:
            events.append(Event(
                EventType.YAWN,
                severity=min(1.0, (mar - self.MAR_YAWN) / 0.4 + 0.5),
                metadata={"mar": mar},
            ))

        if abs(pitch) > self.HEAD_PITCH_TILT:
            events.append(Event(EventType.HEAD_NOD, severity=min(1.0, abs(pitch)),
                                metadata={"pitch": pitch}))

        if abs(yaw) > self.HEAD_YAW_TILT:
            events.append(Event(EventType.DISTRACTION, severity=min(1.0, abs(yaw)),
                                metadata={"yaw": yaw}))

        return events


def detect_events(detection: Dict[str, Any]) -> List[Event]:
    """Module-level shortcut using default thresholds."""
    return EventDetector().detect(detection)