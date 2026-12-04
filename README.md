# 🚗 Real-Time Driver Drowsiness Detection System

An active, real-time driver monitoring system built with **MediaPipe Tasks**, **WebRTC**, and **FastAPI**. 
Unlike passive photo-upload demos, this system streams live video continuously, analyzes facial landmarks in real-time, and triggers an active audio alarm to physically wake the driver.


## 🔥 Key Features

- **Continuous Real-Time Streaming:** Uses `streamlit-webrtc` to process live browser video at ~1 FPS (CPU-bound via MediaPipe) without manual photo uploads.
- **Active Audio Intervention:** Integrates a threaded audio alarm (`pygame`) that plays a 1000Hz siren when the driver enters a HIGH risk state (microsleep).
- **Temporal State Machine:** Filters out natural blinks using a sliding window (`ALERT → DROWSY → MICROSLEEP`).
- **Multi-Signal Risk Scoring:** Fuses EAR (Eye Aspect Ratio), MAR (Mouth Aspect Ratio), head pose, and discrete events (Yawning, Nodding) into a weighted risk score.
- **FastAPI Backend:** Exposes REST endpoints for frame analysis, video uploads, and SQLite-backed session reports.
- **Graceful Degradation:** Missing face, bad frames, or missing model gracefully fall back without crashing the service.

## 📊 Evaluation & Real-World Validation

### 1. Offline Validation (Labeled Frames)
**Validation session** (self-recorded, 10 sampled frames):

| Threshold | Precision | Recall | F1 | Accuracy | TP | TN | FP | FN |
|---|---|---|---|---|---|---|---|---|
| **MEDIUM+** (sensitive) | 0.714 | **1.000** | 0.833 | 0.800 | 5 | 3 | 2 | 0 |
| **HIGH-only** (strict)    | **1.000** | 0.800 | 0.889 | 0.900 | 4 | 5 | 0 | 1 |

- At **MEDIUM+**, the system catches **every drowsy frame** (recall = 1.0) at the cost of 2 false alerts on blink frames — the correct trade-off for a safety system.
- At **HIGH-only**, the system **never falsely alerts** (precision = 1.0) but misses 1 borderline frame that fell just below the HIGH cutoff.

### 2. Live WebRTC Session (119 Frames / 118 Seconds)
During a continuous live-stream test, the system processed 119 frames and successfully triggered active audio interventions.

| Metric | Value |
|---|---|
| **Total Frames Processed** | 119 |
| **Average Risk Score** | 0.39 |
| **Max Risk Score** | 0.83 (Triggered Alarm) |
| **HIGH-Risk Alerts** | 9 |
| **Max Risk Level** | HIGH |

**Live Event Log (Frame-Level):**
| Event Type | Count |
|---|---|
| `EYE_CLOSURE` | 28 |
| `PROLONGED_EYE_CLOSURE` | 26 |
| `HEAD_NOD` | 185 |
| `DISTRACTION` | 11 |
| `NO_FACE` | 15 |

**Key Insights from Live Testing:**
- **Face-Loss Detection:** The system successfully detected **15 frames** where the face was lost (e.g., slumping out of frame), instantly triggering the `NO_FACE` state and firing the audio alarm.
- **Frame-Level Granularity:** 185 `HEAD_NOD` events across 119 frames show that a single 2-second nod generates multiple frame-level events. While accurate for forensic logging, v2.0 will implement a temporal cooldown to group these into discrete incidents.
- **Active Intervention:** 9 frames reached `HIGH` risk (Risk > 0.70), successfully triggering the 1000Hz audio siren.

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Browser Camera] -->|WebRTC Stream| B[Streamlit UI]
    B --> C[DrowsinessDetector<br/>MediaPipe Tasks]
    C --> D[EventDetector<br/>EAR/MAR/Pose]
    C --> E[DrowsinessLogic<br/>Temporal State Machine]
    D --> E
    E --> F[RiskScorer<br/>Weighted Fusion]
    F -->|HIGH Risk| G[Audio Alarm<br/>Pygame Thread]
    F --> H[(SQLite DB<br/>Session Logs)]
    H --> I[HTML Report<br/>Generator]
    
    style G fill:#f96,stroke:#333,stroke-width:2px
    style F fill:#ff9,stroke:#333,stroke-width:2px