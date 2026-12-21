# Project Report: Adaptive Traffic Signal Control with Emergency Preemption

**Repository:** `saket-bhadada/Traffic-management`  
**Scope:** End-to-End 4-Way Signalized Intersection (*Chowk*) Perception, Forecasting, Deterministic Signal Control, 3D Digital Twin, and Production Deployment  
**Audit Date:** December 21, 2026

---

## 1. Executive Summary

This project implements a full-stack **Adaptive Traffic Signal Control System with Emergency Vehicle Preemption** designed for a four-approach signalized intersection (`North`, `East`, `South`, `West`). It bridges real-time computer vision, short-horizon time-series forecasting, safety-critical deterministic traffic engineering, and an interactive 3D/2D operations console—packaged as a clone-and-run system with pre-trained weights, synchronized 3-minute demo feeds, and a multi-stage Docker container.

### Key Verified Results

| Domain | Metric / Indicator | Verified Result | Source |
| :--- | :--- | :--- | :--- |
| **Object Detection (YOLOv8s)** | Overall Test `mAP50` / `mAP50-95` | **92.05%** / **67.83%** | [detector_test_metrics.json](traffic_signal_ml/artifacts/detector_test_metrics.json) |
| **Emergency Detection** | `emergency_vehicle` Test `mAP50` / Recall | **97.05%** / **91.47%** | [detector_test_metrics.json](traffic_signal_ml/artifacts/detector_test_metrics.json) |
| **Queue Forecasting (LSTM)** | Test `MAE` / `MSE` (1s horizon) | **0.4215 veh/s** / **0.4556** | [lstm_predictor.metrics.json](traffic_signal_ml/artifacts/lstm_predictor.metrics.json) |
| **Signal Control vs. 30s Fixed** | Average Vehicle Wait Time | **55.32 s** vs. 150.43 s (**−63.2%**) | [sim_comparison.csv](traffic_signal_ml/artifacts/sim_comparison.csv) |
| **Signal Control vs. 30s Fixed** | Wasted Idle Green Time | **333.0 s** vs. 577.0 s (**−42.3%**) | [sim_comparison.csv](traffic_signal_ml/artifacts/sim_comparison.csv) |
| **Signal Control vs. 30s Fixed** | Total 30-Min Throughput | **1,663 veh** vs. 1,475 veh (**+12.7%**) | [sim_comparison.csv](traffic_signal_ml/artifacts/sim_comparison.csv) |
| **Emergency Preemption** | Mean Emergency Time-to-Green (11 events) | **5.27 s** vs. 38.09 s (**−86.2%**) | [sim_comparison.csv](traffic_signal_ml/artifacts/sim_comparison.csv) |
| **Verification & Quality** | Backend `pytest` / Frontend `oxlint` | **20/20 Passed** / **0 Warnings, 0 Errors** | Live execution (`pytest` + `oxlint`) |

---

## 2. System Architecture & Codebase Inventory

A foundational design principle of the system is the **strict architectural separation between probabilistic ML perception and safety-critical signal actuation**. Neural networks (`YOLOv8s` and `QueueGrowthLSTM`) produce numerical state estimates ($X_t$ and $\widehat{dC}/dt$), while all lamp state transitions are governed by a pure-Python deterministic state machine with zero ML imports—enforced automatically via AST inspection in [test_state_machine.py](traffic_signal_ml/tests/test_state_machine.py).

```mermaid
flowchart LR
    subgraph Ingestion["1. Synchronized 1 Hz Sensing"]
        Feeds["VideoFileFeed / RTSPFeed (N, E, S, W)"]
    end

    subgraph Perception["2. ML Perception & Feature Layer"]
        YOLO["YOLOv8s Detector (Agnostic NMS)"]
        ROI["Polygon ROI Filter (Bottom-Center Anchor)"]
        XT["8-D State Vector X_t"]
        LSTM["2-Layer LSTM (10s Sliding Window -> dC/dt)"]
    end

    subgraph Control["3. Deterministic Zero-ML Control"]
        FSM["5-State PreemptionStateMachine (Safety Invariants)"]
    end

    subgraph Delivery["4. API, Clients & Digital Twin"]
        API["FastAPI REST + WS (/ws/traffic)"]
        LiveUI["React Live Operations Console (/)"]
        SimUI["Three.js 3D / SVG 2D Digital Twin (/simulation)"]
        ST["Streamlit Diagnostic App"]
    end

    Feeds --> YOLO --> ROI --> XT
    XT --> LSTM --> FSM
    XT --> FSM
    FSM --> API --> LiveUI
    FSM -. "ES Module Port" .-> SimUI
    FSM --> ST
```

### Codebase Size & Module Breakdown

| Subsystem | Location | Files | Lines of Code | Primary Stack |
| :--- | :--- | :---: | :---: | :--- |
| **Backend Core & ML Pipeline** | [traffic_signal_ml/src/](traffic_signal_ml/src/) | 33 `.py` | 3,755 | Python 3.11, PyTorch, Ultralytics, OpenCV, FastAPI |
| **Automated Test Suite** | [traffic_signal_ml/tests/](traffic_signal_ml/tests/) | 5 `.py` | 715 | `pytest`, AST checks, mocked OpenCV streams |
| **Configuration Layer** | [traffic_signal_ml/configs/](traffic_signal_ml/configs/) | 5 `.yaml` | 229 | YAML (datasets, class map, ROIs, controller, feeds) |
| **Frontend Operations Console** | [frontend/src/](frontend/src/) | 10 files | 3,732 | React 19, Vite 8, Three.js 0.187, Lucide, CSS tokens |
| **CLI & Deployment** | [main.py](traffic_signal_ml/main.py), [Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml) | 4 files | ~260 | Multi-stage Docker (`node:22-slim` + `python:3.11-slim`) |

---

## 3. Computer Vision & Dataset Engineering

### 3.1 Multi-Source Dataset Unification & Leakage Prevention

Rather than relying on fine-grained vehicle make/model taxonomies, the detector collapses 60+ heterogeneous labels defined in [class_map.yaml](traffic_signal_ml/configs/class_map.yaml) (cars, buses, multi-axle trucks, auto-rickshaws, tempos, motorcycles, ambulances, fire engines) into **2 operational classes**:
- `0: standard_vehicle`
- `1: emergency_vehicle`

Four CC BY 4.0 Roboflow datasets configured in [datasets.yaml](traffic_signal_ml/configs/datasets.yaml) (23,438 raw files total) are ingested and curated via [unify_labels.py](traffic_signal_ml/src/dat/unify_labels.py) and [build_splits.py](traffic_signal_ml/src/dat/build_splits.py):

1. `roboflow-100/vehicles-q0x2v` (capped at `max_images: 1500`)
2. `indian-road-dataset/indian-roads-detection` (capped at `max_images: 2500` — Indian traffic mix including two-wheelers & auto-rickshaws)
3. `aadi-ek5md/ambulance_detection-uzspj` (`max_images: 300`, `pseudo_label_standard: true`)
4. `senior-project-design-2/emergency-vehicle-ambulances` (`pseudo_label_standard: true`)

**Two critical data engineering safeguards** were implemented:
- **Pseudo-Labeling Single-Class Ambulance Frames:** Ambulance datasets typically leave surrounding normal cars unlabeled, which teaches false negatives on regular traffic. [unify_labels.py](traffic_signal_ml/src/dat/unify_labels.py) runs a pretrained vehicle detector (`conf=0.35`, `agnostic_nms=True`) to backfill class-`0` boxes on surrounding vehicles while excluding any prediction overlapping a ground-truth emergency box (`IoU >= 0.25` or center inside the GT box).
- **Group-Aware Stratified Splitting:** Augmentation suffixes (`.rf.<hash>`, `_aug*`) are stripped via regex so all augmented copies of a source frame stay together in the same split, preventing validation/test leakage. Emergency-bearing groups are stratified separately across `70% / 15% / 15%`.

#### Verified Final Dataset Split Distribution

| Split | Images | Proportion | `standard_vehicle` Boxes | `emergency_vehicle` Boxes | Images w/ Emergency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 4,198 | 70.0% | 20,856 | 1,663 | 1,405 |
| **Validation** | 907 | 15.1% | 4,445 | 330 | 301 |
| **Test (Held-Out)** | 894 | 14.9% | 4,414 | 375 | 301 |
| **Total** | **5,999** | **100%** | **29,715** | **2,368** | **2,007** |

### 3.2 Model Training Progression: YOLOv8n vs. YOLOv8s

Two training runs are archived under `traffic_signal_ml/artifacts/yolo_runs/`. Upgrading from `yolov8n` to `yolov8s` (trained for 30 epochs, `imgsz=640`, `batch=8`, `seed=42`, `scale=0.75`, `mosaic=1.0`, AMP enabled on CUDA GPU `0`) yielded a major jump in both localization quality and speed of convergence:

| Model Variant | Epochs | Train Duration | Final Val Precision | Final Val Recall | Final Val `mAP50` | Final Val `mAP50-95` | Weights Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8n** (baseline run) | 50 | 4h 31m (16,254 s) | 0.8849 | 0.8222 | 0.8810 | 0.6229 | 6.5 MB |
| **YOLOv8s** (deployed) | 30 | 1h 07m (4,021 s) | **0.9014** | **0.8814** | **0.9281** | **0.6976** | 22.5 MB |

#### Held-Out Test Split Evaluation (`yolov8s`, Deployed as `detector_best.pt`)

| Class | Precision | Recall | `mAP50` | `mAP50-95` |
| :--- | :---: | :---: | :---: | :---: |
| `standard_vehicle` | 0.8450 | 0.7878 | 0.8705 | 0.5418 |
| `emergency_vehicle` | **0.9378** | **0.9147** | **0.9705** | **0.8148** |
| **Overall (Macro)** | **0.8914** | **0.8513** | **0.9205** | **0.6783** |

| Training & Validation Curves | Normalized Confusion Matrix |
| :---: | :---: |
| ![YOLOv8s Training & Validation Curves](traffic_signal_ml/artifacts/yolo_runs/train_yolov8s/results.png) | ![YOLOv8s Normalized Confusion Matrix](traffic_signal_ml/artifacts/yolo_runs/train_yolov8s/confusion_matrix_normalized.png) |

### 3.3 Production Inference Wrapper

[detector.py](traffic_signal_ml/src/detection/detector.py) wraps Ultralytics `YOLO` inference with `conf=0.25`, `iou=0.45`, and **`agnostic_nms=True`**—preventing an ambulance from being double-counted simultaneously as both a `standard_vehicle` and an `emergency_vehicle`. If trained weights are absent during synthetic testing, it degrades cleanly to an OpenCV BGR contour marker detector (`_detect_synthetic_markers`).

---

## 4. Spatial Feature Extraction & LSTM Queue-Growth Forecasting

### 4.1 Polygon ROI Filtering & 8-D State Vector

Implemented in [lane_density.py](traffic_signal_ml/src/features/lane_density.py) and [feature_vector.py](traffic_signal_ml/src/features/feature_vector.py):
- **Ground-Plane Anchoring:** Each detection box `[x1, y1, x2, y2]` is mapped to its **bottom-center tire contact point** $(0.5(x_1 + x_2),\, y_2)$ rather than box centroid, preventing tall vehicles (buses/ambulances) from projecting outside their perspective lane polygon.
- **Trapezoid ROI Mask:** Tested via `cv2.pointPolygonTest` against the 4-vertex polygon configured in [lanes.yaml](traffic_signal_ml/configs/lanes.yaml) (`[[120,80], [520,80], [600,460], [40,460]]` on `640×480` frames), with an optional `normalize_by_area` toggle.
- **State Vector:** Assembled every tick ($1\text{ Hz}$) and logged to `artifacts/feature_vectors_xt.csv`:

$$X_t = \left[C_N,\, C_E,\, C_S,\, C_W,\, E_N,\, E_E,\, E_S,\, E_W\right] \in \mathbb{R}^8$$

### 4.2 Two-Layer PyTorch LSTM Forecaster

Implemented in [dataset.py](traffic_signal_ml/src/prediction/dataset.py), [lstm_model.py](traffic_signal_ml/src/prediction/lstm_model.py), and [train_lstm.py](traffic_signal_ml/src/prediction/train_lstm.py):
- **Architecture:** `nn.LSTM(input_size=8, hidden_size=64, num_layers=2, batch_first=True)` followed by `nn.Linear(64, 4)` projecting the final hidden state $h_t$ to predicted 1-second forward queue growth rates:

$$\hat{y}_t = \left[\frac{\widehat{dC}_N}{dt},\, \frac{\widehat{dC}_E}{dt},\, \frac{\widehat{dC}_S}{dt},\, \frac{\widehat{dC}_W}{dt}\right] \in \mathbb{R}^4$$

- **Online Execution:** `OnlineQueuePredictor` maintains a `deque(maxlen=10)` circular buffer, left-padding with $X_0$ during the first 9 warm-up ticks, and runs CPU `torch.no_grad()` inference every second.
- **Training Protocol & Metrics:** Trained with Adam (`lr=0.001`, `batch_size=32`, `epochs=15`, `MSELoss`) using a strict chronological `70% / 15% / 15%` split (`2,090` train / `440` val / `440` test sliding windows from a 3,000-step synthetic trace):
  - **Best Validation MSE:** `0.39626`
  - **Test MSE:** `0.45556`
  - **Test MAE:** `0.4215 veh/s`
  - **Model Checkpoint:** `artifacts/lstm_predictor.pt` (214 KB; `trained_on_synthetic: true`)

---

## 5. Deterministic 5-State Signal Controller

Implemented in [state_machine.py](traffic_signal_ml/src/control/state_machine.py) and wrapped by [controller.py](traffic_signal_ml/src/control/controller.py) with incremental transition audit logging to `artifacts/controller_transitions.csv`.

### 5.1 Dynamic Adaptive Green Allocation

During `ADAPTIVE_GREEN` on active lane $i$, the target green duration is recomputed every second and remaining green is updated continuously as $\max(0,\, \text{target\_green}_i - \text{elapsed})$:

$$\text{target\_green}_i = \text{clamp}\!\left(15.0 + 1.5 \cdot C_i + 4.0 \cdot \max\!\left(\frac{\widehat{dC}_i}{dt},\, 0\right),\; 10.0,\; 60.0\right)$$

Negative $\widehat{dC}_i/dt$ values (normal green discharge) are floored at `0` so the timer does not prematurely collapse while a platoon is still discharging.

### 5.2 Threshold-Gated Buffered Car-Count Priority

Configured in [controller.yaml](traffic_signal_ml/configs/controller.yaml), this layer balances responsiveness to heavy queues against stability and fairness:
1. **Threshold Gate (`car_count_priority_threshold = 10`):** When all waiting lanes have $C_\ell < 10$, priority switching is inactive and the intersection rotates strictly clockwise (`N -> E -> S -> W`).
2. **Switch Condition & Hysteresis Buffer (`car_count_switch_buffer = 6s`):** When a waiting lane $j$ has $C_j \ge 10$ AND either the active lane drops below `10`, $C_j \ge C_{\text{active}} + 5$ (`margin = 5`), or lane $j$'s red wait hits `120s`, a buffer timer accumulates continuously. Transient single-frame spikes reset the buffer to `0s`.
3. **Hard Minimum Green & Starvation Guard:** Early switching only triggers after both `min_green` (`10s`) and the `6s` sustained buffer are satisfied, always transitioning through `AMBER` (`3s`) $\rightarrow$ `ALL_RED` (`1s`). A `max_lane_red_wait = 120s` guard breaks ties when multiple approaches exceed threshold simultaneously.

### 5.3 Five-State Emergency Preemption FSM

Emergency detection ($E_j > 0$) overrides both normal cycling and pending car-count buffers across five explicit states:

```mermaid
stateDiagram-v2
    [*] --> ADAPTIVE_GREEN
    ADAPTIVE_GREEN --> EMERGENCY_GREEN : "Emergency on active lane (j == i)"
    ADAPTIVE_GREEN --> TRUNCATED_GREEN : "Emergency on j != i & rem > 4s (set 2s)"
    ADAPTIVE_GREEN --> AMBER : "Expiry / Count buffer / Preempt rem <= 4s"
    TRUNCATED_GREEN --> AMBER : "2s elapsed"
    AMBER --> ALL_RED : "3s elapsed"
    ALL_RED --> EMERGENCY_GREEN : "Preempt target j pending"
    ALL_RED --> ADAPTIVE_GREEN : "Next clockwise (i+1) or Threshold priority"
    EMERGENCY_GREEN --> AMBER : "Emergency cleared (E_j == 0)"
```

- **Hard Safety Invariants:** Every phase change enforces `3.0s` `AMBER` and `1.0s` `ALL_RED` clearance. Only one approach ever displays `GREEN` or `AMBER` at any tick.
- **Deterministic Post-Preemption Recovery:** Before preemption starts, `resume_clockwise_index = (i + 1) % 4` is saved; once $E_j = 0$, the intersection clears safely and resumes clockwise at phase $(i + 1)$ so skipped approaches are never starved.

---

## 6. Counterfactual Simulation & Benchmark Evaluation

[synthetic_traffic.py](traffic_signal_ml/src/sim/synthetic_traffic.py), [intersection_sim.py](traffic_signal_ml/src/sim/intersection_sim.py), [baseline_fixed.py](traffic_signal_ml/src/sim/baseline_fixed.py), and [compare.py](traffic_signal_ml/src/evaluation/compare.py) evaluate both controllers on the **exact same seeded 1,800-second (30-minute) arrival trace** (`seed=42`):
- **Asymmetric Arrival Rates:** N/S arterial (`0.34` / `0.30 veh/s`) vs. E/W cross-street (`0.14` / `0.12 veh/s`) modulated by 240-second platoon burst (`2.4×`) and lull (`0.25×`) waves.
- **Queue Physics:** Individual FIFO vehicle arrival timestamps, `1.5 veh/s` saturation discharge rate with fractional carry-over, identical `3s` Amber / `1s` All-Red clearances, and `11` stochastic emergency vehicle arrivals.

| Performance Metric | Fixed-Timer Baseline (30s) | Adaptive + Emergency Preemption | Absolute Delta | Relative Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **Average Vehicle Wait Time (s)** | 150.43 s | **55.32 s** | −95.11 s | **−63.2%** |
| **Wasted Idle Green Time (s)** | 577.0 s | **333.0 s** | −244.0 s | **−42.3%** |
| **Total Throughput (vehicles)** | 1,475 veh | **1,663 veh** | +188 veh | **+12.7%** |
| **Mean Emergency Time-to-Green (s)** | 38.09 s | **5.27 s** | −32.82 s | **−86.2%** |
| **Emergency Events Served** | 11 | **11** | — | — |

---

## 7. Full-Stack Platform, 3D Digital Twin & Deployment

### 7.1 Backend Server & Feed Ingestion
- **FastAPI Server ([api.py](traffic_signal_ml/src/server/api.py)):** Orchestrates `TrafficEngine` across all four approaches, annotates camera frames with yellow ROI polygons and colored vehicle/emergency bounding boxes, encodes JPEG frames (quality 80) to Base64, and serves:
  - `GET /api/health` — Docker/service health check
  - `GET /api/state` — Latest telemetry snapshot (`state`, `active_lane`, `remaining_time`, `lights`, `x_t`, `dc_dt`, `images`, `detections`, `recent_transitions`)
  - `POST /api/step` & `POST /api/reset` — Single-tick step and feed/controller reset
  - `WS /ws/traffic` — Live `1 Hz` streaming telemetry + annotated video frames
  - **Built SPA Catch-All:** Automatically mounts and serves `frontend/dist/` when present (used in Docker production deployments).
- **Synchronized Feed Abstraction:** Supports both local MP4 replay ([video_file_feed.py](traffic_signal_ml/src/feeds/video_file_feed.py) — bundled with four `640×480 @ 5 fps`, `180s` approach videos totaling `54.7 MB`) and live network camera streams ([rtsp_feed.py](traffic_signal_ml/src/feeds/rtsp_feed.py) supporting `rtsp://`, `rtsps://`, `http://`, `https://` with FFmpeg buffer=1 and automatic reconnect).
- **Alternative Interfaces:** Headless CLI ([main.py](traffic_signal_ml/main.py) `--mode sim | video`) and standalone Python Streamlit UI ([src/dashboard/app.py](traffic_signal_ml/src/dashboard/app.py)).

### 7.2 React 19 + Three.js Operations Console

![Operations Console Screenshot](frontend/public/ui-console.png)

Built with **React 19.3**, **Vite 8.3**, **Three.js 0.187**, and **Lucide React** on a dark slate SCADA token system (`index.css`, `DM Sans` + tabular numerals `.num`), routed via History API in [App.jsx](frontend/src/App.jsx):
- **Live Camera Console (`/`, [LiveDashboard.jsx](frontend/src/pages/LiveDashboard.jsx)):** Connects to `ws://localhost:8000/ws/traffic` (or same-origin `ws(s)://` in Docker) with 2s auto-reconnect, displays a 2×2 annotated camera grid (`North`, `East`, `South`, `West`), active signal countdown (`HOLD` during emergency), per-approach counts with `+E` badges, and `Pause/Resume`, `Step`, and `Reset` controls.
- **Interactive 3D/2D Simulation (`/simulation`, [SimulationPage.jsx](frontend/src/pages/SimulationPage.jsx)):** Powered by a full ES-module port of the Python state machine and queue physics ([stateMachine.js](frontend/src/simulation/stateMachine.js), 1,042 LOC), running completely client-side with zero backend latency.
  - **3D Scene ([ThreeIntersectionScene.jsx](frontend/src/components/ThreeIntersectionScene.jsx), 788 LOC):** WebGL scene with `OrbitControls`, `ISO / TOP / N-S / E-W` camera presets, cantilever signal masts with dynamic road light washes, pre-allocated car and ambulance mesh pools interpolated at 60 FPS, flashing red/blue ambulance beacons, and 1-click toggle to an orthographic 2D SVG schematic ([IntersectionDiagram.jsx](frontend/src/components/IntersectionDiagram.jsx)).
  - **Operator Controls:** `0.5x–4x` playback speed, traffic flow presets (`Manual`, `Light`, `Normal`, `Rush hour`), per-lane `+5` cars / `Emg` / `Clear` triggers, and live `Priority by count` threshold (`6–20 cars`) and buffer (`4–12s`) selectors.

### 7.3 Containerized Deployment

[Dockerfile](Dockerfile) uses a clean 2-stage build (`node:22-slim` compiles the React/Three.js bundle → `python:3.11-slim` installs CPU PyTorch, Ultralytics, OpenCV-headless, and FastAPI, copies pre-trained weights and demo videos, and serves both the API and SPA on port `8000` with an active `/api/health` Docker `HEALTHCHECK`), orchestrated via [docker-compose.yml](docker-compose.yml).

---

## 8. Verification Results & Git Evolution

### 8.1 Automated Tests & Static Analysis (Executed Live)

- **Backend Test Suite (`pytest traffic_signal_ml/tests -v`):** **20 / 20 PASSED** in `19.35s` (Python 3.11.9, pytest 9.2.0):
  - `test_state_machine.py` (9 tests): AST zero-ML import verification, min/max green clamping, clockwise rotation, `> 4s` truncation vs. `<= 4s` normal expiry preemption, below-threshold clockwise preservation, `>= 10` car threshold + `6s` buffer switching, `120s` starvation tie-breaker, and emergency override of pending buffers.
  - `test_features_and_feeds.py` (4 tests): `X_t` ordering, ROI area normalization, 4-lane lockstep timestamps, and non-destructive `ensure_demo_videos`.
  - `test_prediction_and_sim.py` (4 tests): Group-aware leak-free splitting, class-map unification, LSTM window/forward tensor shapes, and Adaptive vs. Fixed-Timer simulation superiority.
  - `test_rtsp_feed.py` (3 tests): 4-lane RTSP yield/close lifecycle, URL scheme validation, and missing-lane rejection.
- **Frontend Linter (`cd frontend && npm run lint` via `oxlint`):** **0 warnings, 0 errors** across 8 source files (104 rules checked in `113ms`).

### 8.2 Project Development Trajectory

Git history reflects disciplined iterative engineering:
1. Initial end-to-end prototype (`0ff388a`): core ML, controller, FastAPI, Streamlit, and React scaffolding.
2. Dataset curation & YOLOv8s retraining (`a6a0127`, `a197345`): multi-scene Indian traffic + ambulance pseudo-labeling + agnostic NMS.
3. 3D Three.js Digital Twin & buffered count priority (`3e4f019`): full browser-side simulation and interactive 3D/2D intersection.
4. UI/UX refinement (`2a6f0e7`, `bb1a9f6`, `9a8c2f9`): strict dark SCADA design tokens, minimal workspace layout, threshold-gated priority, and bundled 3-minute demo videos + pre-trained LSTM/YOLO weights.
5. Documentation & containerization (`d37f111`, `2639c0e`, `efd81d1`): comprehensive README and production multi-stage Docker + FastAPI SPA serving.

---

## 9. Technical Findings & Recommendations

> [!IMPORTANT]
> The codebase is functional, well-tested, and deployment-ready for demos and simulations. The following engineering audit items should be addressed before multi-client or physical field deployment.

1. **Consolidate Duplicate Data Pipeline Packages (`src/data/` vs. `src/dat/`):**
   - Both [traffic_signal_ml/src/data/](traffic_signal_ml/src/data/) (original pipeline, imported by `test_prediction_and_sim.py`) and [traffic_signal_ml/src/dat/](traffic_signal_ml/src/dat/) (newer pipeline with `pseudo_label_standard`, `max_images` downsampling, polygon parsing, and `check_class.py`) coexist in the repository. Merging the enhanced logic from `src/dat/` into `src/data/` and removing `src/dat/` will eliminate maintenance drift and ensure tests cover the active training data pipeline.
2. **Thread/Concurrency Safety in FastAPI `TrafficEngine`:**
   - In [api.py](traffic_signal_ml/src/server/api.py), a single global `engine` singleton is stepped directly inside each `websocket_traffic` connection loop (`payload = engine.step()`). If two browser tabs connect to `/ws/traffic` simultaneously, both loops advance the same shared `VideoFileFeed` and `TrafficSignalController` at `2×` speed and can race on OpenCV capture reads. Refactoring to a single background producer task broadcasting snapshots to all connected WebSocket subscribers (protected by an `asyncio.Lock`) will make multi-client viewing safe.
3. **Retrain LSTM on Real Camera Telemetry:**
   - [lstm_predictor.metrics.json](traffic_signal_ml/artifacts/lstm_predictor.metrics.json) confirms `trained_on_synthetic: true`. Once deployed against real intersection cameras, logging multi-hour `feature_vectors_xt.csv` traces and retraining `train_lstm.py` on real trajectories will calibrate $dC/dt$ predictions to actual detection jitter and site-specific arrival patterns.
4. **Per-Camera ROI Calibration for Real Intersections:**
   - [lanes.yaml](traffic_signal_ml/configs/lanes.yaml) currently assigns an identical trapezoid polygon (`[[120,80], [520,80], [600,460], [40,460]]`) to all four approaches (`N`, `E`, `S`, `W`). Real roadside CCTV deployments will require per-approach camera mounting calibration and potentially normalized-coordinate ROIs to handle non-`640×480` RTSP resolutions.
5. **Minor Documentation & Repository Hygiene:**
   - Sync exact simulation/LSTM metrics in [README.md](README.md) with the latest generated artifacts (`55.32s` wait / `5.27s` emergency time-to-green in `sim_comparison.csv` vs. `54.5s` / `5.2s` in README; `Val MSE = 0.396` vs. `0.394`).
   - Clean up unused local model weight files (`yolov8n.pt`, `yolov8s.pt`, `weights/yolo26n.pt`, `traffic_signal_ml/weights/yolo26n.pt`) and leftover Vite starter assets (`frontend/src/assets/hero.png`, `react.svg`, `vite.svg`) outside the active `artifacts/` directory.
   - Add automated unit tests for the client-side ES-module state machine ([stateMachine.js](frontend/src/simulation/stateMachine.js)) to guarantee ongoing parity with Python's [state_machine.py](traffic_signal_ml/src/control/state_machine.py).
