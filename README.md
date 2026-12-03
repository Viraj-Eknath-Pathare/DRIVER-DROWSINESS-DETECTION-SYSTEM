# 🚗 Driver Drowsiness Detection System

Real-time driver monitoring using **MediaPipe Tasks FaceLandmarker**,
a **temporal state machine**, and a **weighted multi-signal risk scorer**.
Ships as a FastAPI service + Streamlit live demo.


## Highlights

- **478-point face landmarks** via the modern MediaPipe **Tasks** API
  (works on Python 3.13; the deprecated `mp.solutions` API does not).
- **EAR / MAR / head-pose** computed per frame; combined with discrete events
  (`EYE_CLOSURE`, `YAWN`, `HEAD_NOD`, `NO_FACE`).
- **Temporal state machine** (`ALERT → DROWSY → MICROSLEEP`) to avoid
  blink-triggered false positives.
- **Weighted risk score** with LOW / MEDIUM / HIGH levels.
- **Persistence**: SQLite session store.
- **Reports**: JSON + HTML per session.
- **Graceful fallbacks** everywhere: missing model, no face, bad frame,
  malformed inputs never crash the service.

## Architecture

```mermaid
flowchart LR
    A[Camera / Image] --> B[DrowsinessDetector<br/>MediaPipe FaceLandmarker]
    B --> C[EventDetector<br/>EAR/MAR/Pose thresholds]
    C --> D[DrowsinessLogic<br/>temporal state machine]
    C --> E[RiskScorer<br/>weighted fusion]
    D --> E
    E --> F[(DataStore<br/>SQLite)]
    E --> G[ReportGenerator<br/>JSON/HTML]
    B --> H[FastAPI /analyze/frame]
    H --> F
    F --> I[Streamlit UI<br/>live overlay + CSV]