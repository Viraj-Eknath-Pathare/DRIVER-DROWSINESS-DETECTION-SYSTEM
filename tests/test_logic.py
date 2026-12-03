"""Unit tests for drowsiness logic module."""
import pytest
from src.logic import DrowsinessLogic, DrowsinessState, LogicConfig


class TestDrowsinessLogic:
    """Test cases for DrowsinessLogic class."""
    
    def setup_method(self):
        """Set up fresh logic instance for each test."""
        self.config = LogicConfig(
            ear_threshold=0.25,
            ear_consec_frames=3,
            mar_threshold=0.6,
            mar_consec_frames=3,
            head_tilt_threshold=0.3,
            head_tilt_frames=3,
        )
        self.logic = DrowsinessLogic(self.config)
    
    def test_initial_state_alert(self):
        """Test that initial state is ALERT."""
        assert self.logic.state == DrowsinessState.ALERT
    
    def test_alert_when_eyes_open(self):
        """Test ALERT state when eyes are open (high EAR)."""
        for _ in range(10):
            state = self.logic.update(
                ear=0.35,  # Above threshold
                mar=0.1,
                head_pose={"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
            )
        assert state == DrowsinessState.ALERT
    
    def test_drowsy_when_eyes_closed_sustained(self):
        """Test DROWSY state when eyes closed for consecutive frames."""
        # First few frames - eyes open
        for _ in range(5):
            self.logic.update(
                ear=0.35,
                mar=0.1,
                head_pose={"pitch": 0.0, "yaw": 0.0},
            )
        
        # Now eyes closed for threshold frames
        for _ in range(5):
            state = self.logic.update(
                ear=0.15,  # Below threshold
                mar=0.1,
                head_pose={"pitch": 0.0, "yaw": 0.0},
            )
        
        assert state == DrowsinessState.DROWSY
    
    def test_microsleep_when_eyes_closed_long(self):
        """Test MICROSLEEP when eyes closed for very long."""
        # Eyes closed for 2x threshold
        for _ in range(10):
            state = self.logic.update(
                ear=0.15,
                mar=0.1,
                head_pose={"pitch": 0.0, "yaw": 0.0},
            )
        
        assert state == DrowsinessState.MICROSLEEP
    
    def test_drowsy_when_yawning(self):
        """Test DROWSY detection via yawning (high MAR)."""
        for _ in range(5):
            state = self.logic.update(
                ear=0.35,  # Eyes open
                mar=0.8,   # High MAR (yawning)
                head_pose={"pitch": 0.0, "yaw": 0.0},
            )
        
        assert state == DrowsinessState.DROWSY
    
    def test_drowsy_when_head_tilted(self):
        """Test DROWSY detection via head tilt."""
        for _ in range(5):
            state = self.logic.update(
                ear=0.35,
                mar=0.1,
                head_pose={"pitch": 0.5, "yaw": 0.0},  # Tilted
            )
        
        assert state == DrowsinessState.DROWSY
    
    def test_reset_clears_state(self):
        """Test that reset() clears all state."""
        # Create drowsy state
        for _ in range(10):
            self.logic.update(ear=0.15, mar=0.8, head_pose={"pitch": 0.5, "yaw": 0.5})
        
        assert self.logic.state == DrowsinessState.MICROSLEEP
        
        self.logic.reset()
        assert self.logic.state == DrowsinessState.ALERT
        assert len(self.logic.ear_history) == 0
        assert self.logic.ear_below_count == 0
    
    def test_get_statistics(self):
        """Test statistics computation."""
        self.logic.update(ear=0.3, mar=0.1, head_pose={"pitch": 0.1, "yaw": 0.0})
        self.logic.update(ear=0.2, mar=0.2, head_pose={"pitch": 0.2, "yaw": 0.1})
        
        stats = self.logic.get_statistics()
        assert "ear_mean" in stats
        assert "state" in stats
        assert stats["ear_mean"] == pytest.approx(0.25, 0.01)