"""
Main API entry point for the Driver Drowsiness Detection System.
Provides REST endpoints for real-time drowsiness monitoring.
"""
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime
import numpy as np
import cv2
import io
import sys
import os

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detector import DrowsinessDetector
from src.events import EventDetector, Event
from src.logic import DrowsinessLogic, DrowsinessState
from src.risk import RiskScorer, RiskLevel
from src.report import ReportGenerator
from src.store import DataStore

app = FastAPI(
    title="Driver Drowsiness Detection API",
    description="Real-time drowsiness monitoring system for driver safety",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Shared component instances ----
detector = DrowsinessDetector()
event_detector = EventDetector()
logic = DrowsinessLogic()
risk_scorer = RiskScorer()
report_gen = ReportGenerator()
store = DataStore()


# ============ Pydantic Models ============

class FrameInput(BaseModel):
    image_base64: str = Field(..., description="Base64 encoded image")
    session_id: str = Field(default="default", description="Session identifier")


class EventResponse(BaseModel):
    timestamp: str
    session_id: str
    ear: float
    mar: float
    head_pose: dict
    events: List[str]
    risk_score: float
    risk_level: str
    alert: bool


class SessionSummary(BaseModel):
    session_id: str
    duration_seconds: float
    total_frames: int
    event_counts: dict
    avg_risk_score: float
    max_risk_level: str


class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str


# ============ Helpers ============

def _event_names(events: List[Event]) -> List[str]:
    """Normalize Event objects (or strings) into string names."""
    out = []
    for e in events or []:
        if isinstance(e, Event):
            out.append(e.type.value)
        elif hasattr(e, "value"):
            out.append(str(e.value))
        else:
            out.append(str(e))
    return out


def _risk_level_name(level) -> str:
    if isinstance(level, RiskLevel):
        return level.value if hasattr(level, "value") else str(level)
    return str(level)


# ============ Endpoints ============

@app.get("/", response_model=HealthResponse)
async def root():
    return HealthResponse(
        status="healthy", version="2.0.0",
        timestamp=datetime.now().isoformat(),
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="healthy", version="2.0.0",
        timestamp=datetime.now().isoformat(),
    )


@app.post("/analyze/frame", response_model=EventResponse)
async def analyze_frame(frame: FrameInput):
    """Analyze a single base64-encoded frame."""
    try:
        import base64
        img_bytes = base64.b64decode(frame.image_base64)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image data")

        detection = detector.process_frame(img)
        events = event_detector.detect(detection)
        risk_score, risk_level = risk_scorer.compute(
            events=events,
            ear=detection.get("ear", 1.0),
            mar=detection.get("mar", 0.0),
            head_pose=detection.get("head_pose", {}),
        )

        try:
            store.save_event(
                session_id=frame.session_id,
                timestamp=datetime.now(),
                events=events,
                risk_score=risk_score,
                risk_level=risk_level,
            )
        except Exception:
            # Don't fail the request if persistence fails
            pass

        return EventResponse(
            timestamp=datetime.now().isoformat(),
            session_id=frame.session_id,
            ear=float(detection.get("ear", 0.0)),
            mar=float(detection.get("mar", 0.0)),
            head_pose=detection.get("head_pose", {}),
            events=_event_names(events),
            risk_score=round(float(risk_score), 2),
            risk_level=_risk_level_name(risk_level),
            alert=float(risk_score) > 0.7,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/video")
async def analyze_video(
    file: UploadFile = File(...),
    session_id: str = "default",
):
    """Analyze an uploaded video file."""
    try:
        contents = await file.read()
        temp_path = f"/tmp/{file.filename}"
        with open(temp_path, "wb") as f:
            f.write(contents)

        cap = cv2.VideoCapture(temp_path)
        results = []
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            detection = detector.process_frame(frame)
            events = event_detector.detect(detection)
            risk_score, risk_level = risk_scorer.compute(
                events=events,
                ear=detection.get("ear", 1.0),
                mar=detection.get("mar", 0.0),
                head_pose=detection.get("head_pose", {}),
            )

            results.append({
                "frame": frame_count,
                "events": _event_names(events),
                "risk_score": round(float(risk_score), 2),
                "risk_level": _risk_level_name(risk_level),
            })
            frame_count += 1

        cap.release()
        try:
            os.remove(temp_path)
        except OSError:
            pass

        avg_risk = float(np.mean([r["risk_score"] for r in results])) if results else 0.0
        max_risk = float(max([r["risk_score"] for r in results])) if results else 0.0

        return {
            "session_id": session_id,
            "total_frames": frame_count,
            "avg_risk_score": round(avg_risk, 2),
            "max_risk_score": round(max_risk, 2),
            "events_timeline": results,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/session/{session_id}/summary", response_model=SessionSummary)
async def get_session_summary(session_id: str):
    try:
        data = store.get_session(session_id)
        if not data:
            raise HTTPException(status_code=404, detail="Session not found")
        return SessionSummary(
            session_id=session_id,
            duration_seconds=float(data.get("duration", 0)),
            total_frames=int(data.get("total_frames", 0)),
            event_counts=data.get("event_counts", {}),
            avg_risk_score=float(data.get("avg_risk", 0)),
            max_risk_level=str(data.get("max_risk_level", "LOW")),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/session/{session_id}/report")
async def get_session_report(session_id: str, format: str = "json"):
    try:
        data = store.get_session(session_id)
        if not data:
            raise HTTPException(status_code=404, detail="Session not found")
        return report_gen.generate(data, format=format)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))