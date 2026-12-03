"""One-shot verification of events + risk compatibility surfaces.
Run:  python verify_setup.py
"""
from src.events import Event, EventType, EventDetector
from src.risk import RiskScorer

print("=== Legacy Event construction ===")
e1 = Event("YAWN")
e2 = Event(EventType.YAWN, 1.2, 0.8, {"mar": 0.9})
e3 = Event(type="EYE_CLOSURE", timestamp=2.0)
e4 = Event(event_type="HEAD_NOD", severity=0.7)
print("e1:", e1, "| e2:", e2.type, "| e3:", e3.type, "| e4:", e4.type)
assert e1 == "YAWN" and e1 == EventType.YAWN
assert e2.timestamp == 1.2 and e2.severity == 0.8
assert e3.type == EventType.EYE_CLOSURE
assert e4.type == EventType.HEAD_NOD
print("legacy construction OK")

print("\n=== Detector output -> events ===")
det = {
    "face_detected": True,
    "ear": 0.15,
    "mar": 0.75,
    "head_pose": {"pitch": 0.5, "yaw": 0.1},
}
evs = EventDetector().detect(det)
print("detected:", [str(e) for e in evs])
assert len(evs) >= 2, "Expected multiple events for drowsy frame"

print("\n=== Trip-level risk report ===")
scorer = RiskScorer()
frames = [
    {"events": [],   "ear": 0.30, "mar": 0.10, "head_pose": {}},
    {"events": evs,  "ear": 0.15, "mar": 0.75, "head_pose": {"pitch": 0.5}},
    {"events": [],   "ear": 0.28, "mar": 0.20, "head_pose": {"pitch": 0.1}},
]
report = scorer.score_trip(frames)
print("summary:", report.summary())
print("as dict:", report.to_dict())
print("legacy aliases ->",
      "avg_score:", report.avg_score,
      "| total_frames:", report.total_frames,
      "| level:", report.level.value,
      "| alerts:", report.alerts)

assert report.frame_count == 3
assert report.alert_count >= 1
assert report.overall_level.value in ("LOW", "MEDIUM", "HIGH")
print("\nALL CHECKS PASSED ✅")