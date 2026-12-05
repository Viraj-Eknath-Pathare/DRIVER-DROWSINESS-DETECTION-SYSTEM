"""
Real-time Streamlit WebRTC interface for Driver Drowsiness Detection.
Processes live video continuously without user intervention.
"""
import streamlit as st
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import av
import threading
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
from streamlit_autorefresh import st_autorefresh
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.detector import DrowsinessDetector
from src.events import EventDetector
from src.logic import DrowsinessLogic, DrowsinessState
from src.risk import RiskScorer, RiskLevel
from src.report import ReportGenerator
from src.store import DataStore
from src.alarm import DrowsinessAlarm

st.set_page_config(page_title="Live Drowsiness Monitor", layout="wide")

# --- Initialize persistent components ---
@st.cache_resource
def get_components():
    return {
        "detector": DrowsinessDetector(),
        "events": EventDetector(),
        "logic": DrowsinessLogic(),
        "risk": RiskScorer(),
        "report": ReportGenerator(),
        "store": DataStore(),
        "alarm": DrowsinessAlarm()
    }

components = get_components()

# --- WebRTC Video Processor ---
class DrowsinessVideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.frame_count = 0
        self.lock = threading.Lock()
        self.latest_data = {}
        
    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        
        with self.lock:
            # 1. Run Detection
            detection = components["detector"].process_frame(img)
            events = components["events"].detect(detection)
            
            # 2. Update Temporal Logic
            state = components["logic"].update(
                ear=detection.get("ear", 1.0),
                mar=detection.get("mar", 0.0),
                head_pose=detection.get("head_pose", {}),
            )
            
            # 3. Compute Risk
            risk_score, risk_level = components["risk"].compute(
                events=events,
                ear=detection.get("ear", 1.0),
                mar=detection.get("mar", 0.0),
                head_pose=detection.get("head_pose", {}),
            )
            
            self.frame_count += 1
            
            # --- DEBUG LOGGING ---
            if self.frame_count % 30 == 0:
                print(f"DEBUG: Receiving frames! Count: {self.frame_count}, Face Detected: {detection.get('face_detected')}")
            
            # 4. Graduated Alerts Logic
            if risk_level == RiskLevel.HIGH:
                components["alarm"].start()
            else:
                components["alarm"].stop()

            # 5. Store latest data for UI (throttle to update UI every 10 frames)
            if self.frame_count % 10 == 0:
                event_names = [e.type.value for e in events] if events else []
                self.latest_data = {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "ear": round(float(detection.get("ear", 0.0)), 3),
                    "mar": round(float(detection.get("mar", 0.0)), 3),
                    "state": state.value,
                    "risk": round(float(risk_score), 2),
                    "level": risk_level.value,
                    "events": ", ".join(event_names) if event_names else "—"
                }
                
                # Persist to SQLite
                try:
                    components["store"].save_event(
                        session_id="live_session",
                        timestamp=datetime.now(),
                        events=events,
                        risk_score=risk_score,
                        risk_level=risk_level,
                    )
                except Exception:
                    pass

            # 6. Draw Overlay on Frame
            color = (0, 255, 0) # Green
            if risk_level == RiskLevel.HIGH:
                color = (0, 0, 255) # Red
            elif risk_level == RiskLevel.MEDIUM:
                color = (0, 165, 255) # Orange

            if detection.get("face_detected") and detection.get("landmarks"):
                cv2.putText(img, f"State: {state.value}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(img, f"Risk: {risk_score:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(img, f"EAR: {detection['ear']:.2f} | MAR: {detection['mar']:.2f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            if risk_level == RiskLevel.HIGH:
                cv2.rectangle(img, (0, 0), (img.shape[1], img.shape[0]), (0, 0, 255), 10)
                
        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- UI Layout with Auto-Refresh ---
st_autorefresh(interval=1000, limit=None, key="telemetry_refresh")

st.title("🚗 Live Driver Drowsiness Monitor")
st.markdown("Continuous real-time tracking. **Do not close this tab while driving.**")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 Live Camera Feed")
    webrtc_ctx = webrtc_streamer(
        key="drowsiness-monitor",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=DrowsinessVideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
        # --- TURN SERVER CONFIGURATION ---
        rtc_configuration={
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]},
                {
                    "urls": ["turn:openrelay.metered.ca:80", "turn:openrelay.metered.ca:443"],
                    "username": "openrelayproject",
                    "credential": "openrelayproject"
                }
            ]
        }
    )

with col2:
    st.subheader("📊 Live Telemetry")
    metrics_placeholder = st.empty()
    
    # Poll the video processor for the latest data
    if webrtc_ctx.video_processor:
        data = webrtc_ctx.video_processor.latest_data
        if data:
            with metrics_placeholder.container():
                st.metric("Current State", data["state"])
                st.metric("Risk Level", data["level"], delta_color="inverse")
                
                if data["level"] == "HIGH":
                    st.error("🚨 ALARM ACTIVE - WAKE UP 🚨")
                elif data["level"] == "MEDIUM":
                    st.warning("⚠️ Drowsiness Detected")
                else:
                    st.success("✅ Driver Alert")
                    
                st.text(f"EAR: {data['ear']} | MAR: {data['mar']}")
                st.text(f"Events: {data['events']}")
                st.text(f"Time: {data['time']}")
        else:
            st.info("Waiting for frames... (This may take 5-10 seconds for the TURN server to connect).")
    else:
        st.info("Click 'START' on the video feed to begin monitoring.")

# --- Session Stop Report ---
st.divider()
st.subheader("🛑 Stop Session & Generate Report")
if st.button("Stop & Generate Report"):
    components["alarm"].stop()
    try:
        data = components["store"].get_session("live_session")
        if data:
            report = components["report"].generate(data, format="html")
            st.download_button(
                "📥 Download HTML Report",
                data=report,
                file_name=f"drive_report_{datetime.now().strftime('%Y%m%d_%H%M')}.html",
                mime="text/html",
            )
        else:
            st.warning("No session data found.")
    except Exception as e:
        st.error(f"Report failed: {e}")