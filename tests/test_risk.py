"""
Unit tests for the risk scoring module.

Covers:
- RiskLevel.from_score thresholds
- RiskScorer.compute() per-frame scoring
- RiskScorer.score_trip() trip-level aggregation
- Module-level score_trip() shortcut
- RiskReport legacy aliases (avg_score, total_frames, alerts, level)
"""
import pytest

from src.risk import (
    RiskLevel,
    RiskReport,
    RiskScorer,
    score_trip,
)


class _FakeEvent:
    """Minimal stand-in for src.events.Event (only .severity is used)."""
    def __init__(self, severity: float):
        self.severity = severity


# ---------------------------------------------------------------- RiskLevel

class TestRiskLevel:
    def test_thresholds(self):
        assert RiskLevel.from_score(0.0) == RiskLevel.LOW
        assert RiskLevel.from_score(0.39) == RiskLevel.LOW
        assert RiskLevel.from_score(0.40) == RiskLevel.MEDIUM
        assert RiskLevel.from_score(0.69) == RiskLevel.MEDIUM
        assert RiskLevel.from_score(0.70) == RiskLevel.HIGH
        assert RiskLevel.from_score(1.00) == RiskLevel.HIGH

    def test_custom_thresholds(self):
        assert RiskLevel.from_score(0.5, medium_cut=0.6, high_cut=0.9) == RiskLevel.LOW
        assert RiskLevel.from_score(0.7, medium_cut=0.6, high_cut=0.9) == RiskLevel.MEDIUM
        assert RiskLevel.from_score(0.95, medium_cut=0.6, high_cut=0.9) == RiskLevel.HIGH

    def test_rank(self):
        assert RiskLevel.LOW.rank() < RiskLevel.MEDIUM.rank() < RiskLevel.HIGH.rank()


# ---------------------------------------------------------------- Per-frame

class TestRiskScorerCompute:
    def setup_method(self):
        self.scorer = RiskScorer()

    def test_alert_driver_is_low(self):
        score, level = self.scorer.compute(events=[], ear=0.30, mar=0.10,
                                           head_pose={"pitch": 0.0, "yaw": 0.0})
        assert level == RiskLevel.LOW
        assert score < 0.4

    def test_closed_eyes_raise_score(self):
        """Closed eyes alone raise the score above the alert baseline,
        but don't cross MEDIUM on their own (EAR is only one signal)."""
        score, level = self.scorer.compute(events=[], ear=0.15, mar=0.10,
                                           head_pose={"pitch": 0.0, "yaw": 0.0})
        assert score > 0.0
        assert score < 0.4                    # not enough on its own
        assert level == RiskLevel.LOW

    def test_closed_eyes_plus_event_is_medium_or_high(self):
        """The realistic drowsy case: closed eyes AND a detected event."""
        ev = _FakeEvent(severity=0.8)
        score, level = self.scorer.compute(events=[ev], ear=0.15, mar=0.10,
                                           head_pose={"pitch": 0.0, "yaw": 0.0})
        assert score >= 0.4
        assert level in (RiskLevel.MEDIUM, RiskLevel.HIGH)

    def test_high_severity_event_pushes_high(self):
        ev = _FakeEvent(severity=1.0)
        score, level = self.scorer.compute(events=[ev], ear=0.15, mar=0.80,
                                           head_pose={"pitch": 0.5, "yaw": 0.2})
        assert score >= 0.7
        assert level == RiskLevel.HIGH

    def test_score_bounded_between_zero_and_one(self):
        ev = _FakeEvent(severity=10.0)  # absurd severity must not break bounds
        score, _ = self.scorer.compute(events=[ev], ear=-1.0, mar=5.0,
                                       head_pose={"pitch": 5.0, "yaw": 5.0})
        assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------- Trip-level

class TestRiskScorerScoreTrip:
    def setup_method(self):
        self.scorer = RiskScorer()

    def test_empty_trip(self):
        report = self.scorer.score_trip([])
        assert isinstance(report, RiskReport)
        assert report.frame_count == 0
        assert report.overall_level == RiskLevel.LOW
        assert report.alert_count == 0

    def test_all_alert_trip(self):
        frames = [
            {"events": [], "ear": 0.30, "mar": 0.10, "head_pose": {}},
            {"events": [], "ear": 0.29, "mar": 0.12, "head_pose": {}},
            {"events": [], "ear": 0.31, "mar": 0.09, "head_pose": {}},
        ]
        report = self.scorer.score_trip(frames)
        assert report.frame_count == 3
        assert report.alert_count == 0
        assert report.overall_level in (RiskLevel.LOW, RiskLevel.MEDIUM)

    def test_mixed_trip_contains_alert(self):
        frames = [
            {"events": [], "ear": 0.30, "mar": 0.10, "head_pose": {}},
            {"events": [_FakeEvent(1.0)], "ear": 0.15, "mar": 0.80,
             "head_pose": {"pitch": 0.5}},
            {"events": [], "ear": 0.28, "mar": 0.20, "head_pose": {"pitch": 0.1}},
        ]
        report = self.scorer.score_trip(frames)
        assert report.frame_count == 3
        assert report.alert_count >= 1
        assert report.max_score >= 0.7
        assert sum(report.level_counts.values()) == 3

    def test_parallel_kwargs_form(self):
        report = self.scorer.score_trip(
            events=[[], [_FakeEvent(1.0)]],
            ears=[0.30, 0.15],
            mars=[0.10, 0.80],
            head_poses=[{}, {"pitch": 0.5}],
        )
        assert report.frame_count == 2
        assert report.alert_count >= 1

    def test_custom_alert_threshold(self):
        frames = [{"events": [], "ear": 0.20, "mar": 0.10, "head_pose": {}}]
        low_thresh = self.scorer.score_trip(frames, alert_threshold=0.05)
        high_thresh = self.scorer.score_trip(frames, alert_threshold=0.99)
        assert low_thresh.alert_count >= high_thresh.alert_count


# ---------------------------------------------------------------- Aliases

class TestRiskReportAliases:
    def test_legacy_aliases(self):
        scorer = RiskScorer()
        report = scorer.score_trip([
            {"events": [], "ear": 0.30, "mar": 0.10, "head_pose": {}},
        ])
        assert report.avg_score == report.average_score
        assert report.total_frames == report.frame_count
        assert report.alerts == report.alert_count
        assert report.level == report.overall_level

    def test_to_dict_round_trip(self):
        report = RiskScorer().score_trip([
            {"events": [], "ear": 0.25, "mar": 0.30, "head_pose": {}},
        ])
        d = report.to_dict()
        assert set(d.keys()) == {
            "frame_count", "max_score", "average_score",
            "overall_level", "alert_count", "level_counts", "alert_threshold",
        }
        assert d["overall_level"] in ("LOW", "MEDIUM", "HIGH")

    def test_summary_is_string(self):
        report = RiskScorer().score_trip([])
        assert isinstance(report.summary(), str)


# ---------------------------------------------------------------- Module shortcut

class TestModuleLevelScoreTrip:
    def test_importable_and_callable(self):
        report = score_trip([
            {"events": [], "ear": 0.30, "mar": 0.10, "head_pose": {}},
        ])
        assert isinstance(report, RiskReport)
        assert report.frame_count == 1

    def test_empty(self):
        report = score_trip([])
        assert report.frame_count == 0
        assert report.overall_level == RiskLevel.LOW