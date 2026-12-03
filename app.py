"""
Streamlit UI for Driver Drowsiness Detection.

Uses st.camera_input for a dependency-light live demo.
Exposes a CSV export of the session timeline (same format as before,
but with the corrected `state` column now populated by DrowsinessLogic).
"""
import streamlit as st
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.detector import DrowsinessDetector
from src.events import EventDetector
from src.logic import DrowsinessLogic, DrowsinessState
from src.risk import RiskScorer, RiskLevel
from src.report import ReportGenerator
from src.store import DataStore

st.set_page_config(
    page_title="Driver Drowsiness Detection",
    page_icon="🚗",
    layout="wide",
)

st.title("🚗 Driver Drowsiness Detection System")
st.caption("MediaPipe Tasks FaceLandmarker + temporal logic + weighted risk")

# ---------------- Sidebar ----------------
st.sidebar.header("⚙️ Configuration")
ear_threshold = st.sidebar.slider("EAR Threshold", 0.10, 0.40, 0.25, 0.01)
mar_threshold = st.sidebar.slider("MAR Threshold", 0.30, 1.00, 0.60, 0.05)
alert_threshold = st.sidebar.slider("Alert Risk Threshold", 0.30, 1.00, 0.70, 0.05)
session_id = st.sidebar.text_input("Session ID", "session_001")

# ---------------- Persistent components ----------------
@st.cache_resource
def get_components():
    """One instance per process — critical for temporal logic."""
    return {
        "detector": DrowsinessDetector(),
        "events": EventDetector(),
        "logic": DrowsinessLogic(),
        "risk": RiskScorer(),
        "report": ReportGenerator(),
        "store": DataStore(),
    }

components = get_components()

# Apply sidebar thresholds to logic & events
components["logic"].config.ear_threshold = ear_threshold
components["logic"].config.mar_threshold = mar_threshold
components["events"].EAR_CLOSED = ear_threshold
components["events"].MAR_YAWN = mar_threshold

# ---------------- Session state ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- Layout ----------------
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 Live Camera")
    st.info("Click 'Take Photo' to analyze the current frame. "
            "Repeat to build a timeline and let the state machine accumulate.")
    img_file = st.camera_input("Capture a frame")

with col2:
    st.subheader("📊 Latest Metrics")
    metrics_placeholder = st.empty()

# ---------------- Process frame ----------------
if img_file is not None:
    file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    detection = components["detector"].process_frame(img)
    events = components["events"].detect(detection)
    state = components["logic"].update(
        ear=detection.get("ear", 1.0),
        mar=detection.get("mar", 0.0),
        head_pose=detection.get("head_pose", {}),
    )
    risk_score, risk_level = components["risk"].compute(
        events=events,
        ear=detection.get("ear", 1.0),
        mar=detection.get("mar", 0.0),
        head_pose=detection.get("head_pose", {}),
    )

    # Persist to SQLite
    try:
        components["store"].save_event(
            session_id=session_id,
            timestamp=datetime.now(),
            events=events,
            risk_score=risk_score,
            risk_level=risk_level,
        )
    except Exception as e:
        st.warning(f"Persistence failed: {e}")

    # ---- Build history row ----
    event_names = [
        e.type.value if hasattr(e, "type") else str(e)
        for e in events
    ]
    state_value = state.value if hasattr(state, "value") else str(state)
    level_value = risk_level.value if hasattr(risk_level, "value") else str(risk_level)

    row = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "ear": round(float(detection.get("ear", 0.0)), 3),
        "mar": round(float(detection.get("mar", 0.0)), 3),
        "state": state_value,           # ← now correctly populated
        "risk": round(float(risk_score), 2),
        "level": level_value,
        "events": ", ".join(event_names) if event_names else "—",
    }
    st.session_state.history.append(row)

    # ---- Overlay ----
    color = (0, 255, 0)
    if level_value == "HIGH":
        color = (0, 0, 255)
    elif level_value == "MEDIUM":
        color = (0, 165, 255)

    annotated = img.copy()
    cv2.putText(annotated, f"State: {state_value}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(annotated, f"Risk: {risk_score:.2f}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(annotated, f"EAR: {detection.get('ear', 0):.2f}  "
                            f"MAR: {detection.get('mar', 0):.2f}",
                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    if float(risk_score) > alert_threshold:
        cv2.rectangle(annotated, (0, 0),
                      (annotated.shape[1], annotated.shape[0]), (0, 0, 255), 10)

    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
             caption=f"Frame @ {row['time']}",
             use_container_width=True)

    with metrics_placeholder.container():
        st.metric("State", state_value)
        st.metric("EAR", f"{row['ear']:.3f}")
        st.metric("MAR", f"{row['mar']:.3f}")
        st.metric("Risk Score", f"{row['risk']:.2f}")
        st.metric("Risk Level", level_value)
        if float(risk_score) > alert_threshold:
            st.error("🚨 ALERT: Driver may be drowsy!")

# ---------------- Timeline ----------------
st.subheader("📈 Session Timeline")
if st.session_state.history:
    df = pd.DataFrame(st.session_state.history)
    st.dataframe(df, use_container_width=True, height=250)

    # ---- CSV export (same format as user's file) ----
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Download Session CSV",
        data=csv,
        file_name=f"{session_id}_export.csv",
        mime="text/csv",
    )
else:
    st.info("No frames analyzed yet. Take a photo above to start.")

# ---------------- Report ----------------
st.subheader("📄 Session Report")
if st.button("Generate Session Report"):
    try:
        data = components["store"].get_session(session_id)
        if data:
            report = components["report"].generate(data, format="html")
            st.download_button(
                "Download HTML Report",
                data=report,
                file_name=f"{session_id}_report.html",
                mime="text/html",
            )
        else:
            st.warning("No session data available yet.")
    except Exception as e:
        st.error(f"Report generation failed: {e}")

# ---------------- Reset button ----------------
if st.sidebar.button("🔄 Reset Session"):
    st.session_state.history = []
    components["logic"].reset()
    st.sidebar.success("Session reset.")