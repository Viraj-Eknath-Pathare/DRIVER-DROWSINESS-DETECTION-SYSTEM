"""Unit tests for mathematical computations (EAR, MAR, etc.)."""
import pytest
import numpy as np
from src.detector import DrowsinessDetector


class TestEARComputation:
    """Test Eye Aspect Ratio computation."""
    
    def setup_method(self):
        self.detector = DrowsinessDetector()
    
    def teardown_method(self):
        self.detector.close()
    
    def test_ear_open_eyes(self):
        """Test EAR computation for open eyes."""
        # Simulate open eye points (hexagon shape)
        eye_points = [
            (0, 0),    # p1 - left corner
            (2, 3),    # p2 - upper left
            (4, 4),    # p3 - upper right
            (6, 0),    # p4 - right corner
            (4, -4),   # p5 - lower right
            (2, -3),   # p6 - lower left
        ]
        ear = self.detector._compute_ear(eye_points)
        # Open eye should have EAR > 0.25
        assert ear > 0.2
    
    def test_ear_closed_eyes(self):
        """Test EAR computation for closed eyes."""
        # Simulate closed eye points (flat line)
        eye_points = [
            (0, 0),
            (2, 0.1),
            (4, 0.1),
            (6, 0),
            (4, -0.1),
            (2, -0.1),
        ]
        ear = self.detector._compute_ear(eye_points)
        # Closed eye should have low EAR
        assert ear < 0.15
    
    def test_ear_invalid_points(self):
        """Test EAR with wrong number of points returns 1.0."""
        ear = self.detector._compute_ear([(0, 0), (1, 1)])
        assert ear == 1.0


class TestMARComputation:
    """Test Mouth Aspect Ratio computation."""
    
    def setup_method(self):
        self.detector = DrowsinessDetector()
    
    def teardown_method(self):
        self.detector.close()
    
    def test_mar_closed_mouth(self):
        """Test MAR for closed mouth."""
        mouth_points = [
            (0, 0),   # left corner
            (10, 0),  # right corner
            (5, 1),   # top lip
            (5, -1),  # bottom lip
        ]
        mar = self.detector._compute_mar(mouth_points)
        # Closed mouth should have low MAR
        assert mar < 0.3
    
    def test_mar_open_mouth(self):
        """Test MAR for open mouth (yawning)."""
        mouth_points = [
            (0, 0),     # left corner
            (10, 0),    # right corner
            (5, 8),     # top lip (far up)
            (5, -8),    # bottom lip (far down)
        ]
        mar = self.detector._compute_mar(mouth_points)
        # Open mouth should have high MAR
        assert mar > 0.5
    
    def test_mar_invalid_points(self):
        """Test MAR with wrong number of points returns 0.0."""
        mar = self.detector._compute_mar([(0, 0), (1, 1)])
        assert mar == 0.0


class TestHeadPose:
    """Test head pose estimation."""
    
    def test_head_pose_estimation(self):
        """Test that head pose returns valid dict."""
        # This would need actual landmarks, so we test the structure
        from src.detector import FaceLandmarks
        pose = FaceLandmarks().head_pose
        assert isinstance(pose, dict)