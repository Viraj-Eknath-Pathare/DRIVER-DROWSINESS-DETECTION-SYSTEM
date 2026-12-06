# 🚗 Real-Time Driver Drowsiness Detection System

An active, real-time driver monitoring system designed to prevent road accidents by detecting microsleep and fatigue. Unlike passive diagnostic tools, this system processes continuous WebRTC video streams, applies a temporal state machine to filter out natural blinks, and triggers an active 1000Hz audio intervention when the driver is at risk.

## 🔥 Key Features

- **Continuous WebRTC Streaming:** Processes live browser video at 15+ FPS without manual user intervention or photo uploads.
- **Active Audio Intervention:** Integrates a threaded `pygame` audio module that triggers a loud 1000Hz siren during high-risk microsleep events.
- **Temporal State Machine:** Utilizes a sliding window (`ALERT → DROWSY → MICROSLEEP`) to prevent false alarms from natural eye blinks.
- **Multi-Signal Risk Scoring:** Fuses Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), head pose, and discrete events (yawning, nodding) into a unified risk score.
- **Automated Reporting:** Generates session forensic reports in JSON and HTML, backed by a SQLite data store.
- **Graceful Degradation:** The pipeline safely handles missing faces, corrupted frames, or uninitialized models without crashing the server.

## 📊 Evaluation & Real-World Validation

### 1. Offline Validation (Labeled Frames)
Validated against a manually labeled, self-recorded session to evaluate the precision/recall trade-off:

| Threshold | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|
| **MEDIUM+** (Sensitive) | 0.714 | **1.000** | 0.833 | 0.800 |
| **HIGH-only** (Strict) | **1.000** | 0.800 | 0.889 | 0.900 |

**Safety Trade-off Analysis:**
- At **MEDIUM+**, the system achieves **100% recall** (catches every drowsy frame) at the cost of 2 false alerts on blink frames. This is the correct configuration for a safety-critical system where a missed microsleep is catastrophic.
- At **HIGH-only**, the system achieves **100% precision** (zero false alerts) but misses 1 borderline frame that fell just below the risk cutoff. 
- Both thresholds are fully configurable via the `RiskScorer(high_cut=...)` argument.

### 2. Live WebRTC Session (119 Frames / 118 Seconds)
During continuous live-stream testing, the system successfully triggered active audio interventions:

| Metric | Value |
|---|---|
| **Total Frames Processed** | 119 |
| **Average Risk Score** | 0.39 |
| **Max Risk Score** | 0.83 (Triggered Alarm) |
| **HIGH-Risk Alerts** | 9 |
| **Face-Loss Events (`NO_FACE`)** | 15 |

**Key Insights from Live Testing:**
- **Face-Loss Detection:** The system successfully detected 15 frames where the face was lost (simulating a driver slumping out of frame), instantly triggering the `NO_FACE` state and firing the audio alarm.
- **Active Intervention:** 9 frames reached `HIGH` risk (Risk > 0.70), successfully triggering the 1000Hz audio siren.

## 🏗️ System Architecture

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
    H --> I[HTML/JSON Report<br/>Generator]
    
    style G fill:#f96,stroke:#333,stroke-width:2px
    style F fill:#ff9,stroke:#333,stroke-width:2px
