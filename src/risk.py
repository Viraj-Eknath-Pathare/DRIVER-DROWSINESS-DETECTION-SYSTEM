"""
Risk scoring module.

Provides:
- RiskLevel enum (LOW / MEDIUM / HIGH)
- RiskReport dataclass for trip-level summaries
- RiskScorer.compute(...)          -> (score, level)         [per-frame]
- RiskScorer.score_trip(frames)    -> RiskReport             [trip-level]
- score_trip(frames)               -> RiskReport             [module-level shortcut]
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Any, Iterable, Optional, Tuple
from loguru import logger


class RiskLevel(Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"

    @classmethod
    def from_score(cls, score: float, medium_cut: float = 0.4, high_cut: float = 0.7) -> "RiskLevel":
        if score >= high_cut:
            return cls.HIGH
        if score >= medium_cut:
            return cls.MEDIUM
        return cls.LOW

    def rank(self) -> int:
        return {"LOW": 0, "MEDIUM": 1, "HIGH": 2}[self.value]


@dataclass
class RiskReport:
    """Trip-level risk summary with legacy aliases."""
    frame_count: int = 0
    max_score: float = 0.0
    average_score: float = 0.0
    overall_level: RiskLevel = RiskLevel.LOW
    alert_count: int = 0
    level_counts: Dict[str, int] = field(
        default_factory=lambda: {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
    )
    alert_threshold: float = 0.7

    # Legacy aliases
    @property
    def avg_score(self) -> float:
        return self.average_score

    @property
    def total_frames(self) -> int:
        return self.frame_count

    @property
    def alerts(self) -> int:
        return self.alert_count

    @property
    def level(self) -> RiskLevel:
        return self.overall_level

    def summary(self) -> str:
        return (
            f"Trip risk: {self.overall_level.value} "
            f"(max={self.max_score:.2f}, avg={self.average_score:.2f}, "
            f"frames={self.frame_count}, alerts={self.alert_count})"
        )

    def to_dict(self) -> dict:
        return {
            "frame_count": self.frame_count,
            "max_score": round(self.max_score, 4),
            "average_score": round(self.average_score, 4),
            "overall_level": self.overall_level.value,
            "alert_count": self.alert_count,
            "level_counts": dict(self.level_counts),
            "alert_threshold": self.alert_threshold,
        }


class RiskScorer:
    """Weighted risk scorer with per-frame and trip-level scoring."""

    def __init__(
        self,
        w_event: float = 0.50,
        w_ear: float = 0.25,
        w_mar: float = 0.15,
        w_pose: float = 0.10,
        medium_cut: float = 0.40,
        high_cut: float = 0.70,
        alert_threshold: float = 0.70,
    ):
        self.w_event = w_event
        self.w_ear = w_ear
        self.w_mar = w_mar
        self.w_pose = w_pose
        self.medium_cut = medium_cut
        self.high_cut = high_cut
        self.alert_threshold = alert_threshold
        logger.info("RiskScorer initialized")

    def compute(
        self,
        events: List[Any],
        ear: float,
        mar: float,
        head_pose: Dict[str, float],
    ) -> Tuple[float, RiskLevel]:
        event_score = 0.0
        for e in events or []:
            sev = getattr(e, "severity", 0.5)
            event_score = max(event_score, float(sev))

        ear_score = max(0.0, min(1.0, (0.30 - float(ear)) / 0.20))
        mar_score = max(0.0, min(1.0, (float(mar) - 0.40) / 0.50))
        pitch = abs(float((head_pose or {}).get("pitch", 0.0)))
        yaw = abs(float((head_pose or {}).get("yaw", 0.0)))
        pose_score = max(0.0, min(1.0, max(pitch, yaw) / 0.6))

        score = (
            self.w_event * event_score
            + self.w_ear * ear_score
            + self.w_mar * mar_score
            + self.w_pose * pose_score
        )
        score = max(0.0, min(1.0, score))
        level = RiskLevel.from_score(score, self.medium_cut, self.high_cut)
        return score, level

    def score_trip(
        self,
        frames: Optional[Iterable[Dict[str, Any]]] = None,
        *,
        events: Optional[Iterable[List[Any]]] = None,
        ears: Optional[Iterable[float]] = None,
        mars: Optional[Iterable[float]] = None,
        head_poses: Optional[Iterable[Dict[str, float]]] = None,
        alert_threshold: Optional[float] = None,
    ) -> RiskReport:
        threshold = self.alert_threshold if alert_threshold is None else alert_threshold

        frame_dicts: List[Dict[str, Any]] = []
        if frames is not None:
            for f in frames:
                if isinstance(f, dict):
                    frame_dicts.append(f)
                else:
                    frame_dicts.append({"raw": f})
        else:
            events_list = list(events or [])
            ears_list = list(ears or [])
            mars_list = list(mars or [])
            poses_list = list(head_poses or [])
            n = max(len(events_list), len(ears_list), len(mars_list), len(poses_list))
            for i in range(n):
                frame_dicts.append({
                    "events": events_list[i] if i < len(events_list) else [],
                    "ear": ears_list[i] if i < len(ears_list) else 1.0,
                    "mar": mars_list[i] if i < len(mars_list) else 0.0,
                    "head_pose": poses_list[i] if i < len(poses_list) else {},
                })

        report = RiskReport(alert_threshold=threshold)
        if not frame_dicts:
            return report

        scores: List[float] = []
        for f in frame_dicts:
            ev = f.get("events", f.get("detection", {}).get("events", []))
            ear = float(f.get("ear", f.get("detection", {}).get("ear", 1.0)))
            mar = float(f.get("mar", f.get("detection", {}).get("mar", 0.0)))
            pose = f.get("head_pose", f.get("detection", {}).get("head_pose", {})) or {}

            score, level = self.compute(events=ev, ear=ear, mar=mar, head_pose=pose)
            scores.append(score)
            report.level_counts[level.value] += 1
            if score >= threshold:
                report.alert_count += 1
            if score > report.max_score:
                report.max_score = score

        report.frame_count = len(scores)
        report.average_score = sum(scores) / len(scores)
        report.overall_level = RiskLevel.from_score(
            max(report.max_score, report.average_score),
            self.medium_cut, self.high_cut,
        )
        logger.debug(report.summary())
        return report


# ---------------- Module-level shortcut ----------------

_default_scorer = RiskScorer()


def score_trip(
    frames: Optional[Iterable[Dict[str, Any]]] = None,
    *,
    events: Optional[Iterable[List[Any]]] = None,
    ears: Optional[Iterable[float]] = None,
    mars: Optional[Iterable[float]] = None,
    head_poses: Optional[Iterable[Dict[str, float]]] = None,
    alert_threshold: Optional[float] = None,
) -> RiskReport:
    """
    Module-level shortcut:
        from src.risk import score_trip
        report = score_trip(frames)
    Delegates to a shared default RiskScorer instance.
    """
    return _default_scorer.score_trip(
        frames,
        events=events,
        ears=ears,
        mars=mars,
        head_poses=head_poses,
        alert_threshold=alert_threshold,
    )