# Table Cleaning Detection — Video Analytics Prototype

**Stack:** Python 3.8+ · YOLOv8n (Ultralytics) · OpenCV · Pandas · BoT-SORT tracking

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run — all 4 tables (preset zones)
python main.py --video "видео 1.mp4"

# 3. Run — single table via --roi
python main.py --video "видео 1.mp4" --roi 540,190,380,270

# 4. All parameters
python main.py --video "видео 1.mp4" \
    --output output.mp4 \
    --report report.txt \
    --conf 0.40 \
    --no-save-frames
```

### CLI Parameters

| Parameter | Default | Description |
|---|---|---|
| `--video` | *(required)* | Input video path |
| `--output` | `output.mp4` | Output video with visualization |
| `--report` | `report.txt` | Text report with analytics |
| `--roi` | *(all 4 tables)* | Single table zone: `x,y,w,h` |
| `--conf` | `0.40` | YOLOv8n confidence threshold (0–1) |
| `--no-save-frames` | saved | Disable screenshot saving |

---

## Architecture

Built on the **Single Responsibility** principle — each class handles one concern:

```
┌─────────────────────────────────────────────────────────┐
│                    VideoProcessor                        │
│  (orchestrator: reads frames → passes down the chain)   │
├───────────┬────────────────┬──────────────┬──────────────┤
│ Person    │ TableState     │ Overlay      │ Report       │
│ Detector  │ Tracker × N    │ Renderer     │ Generator    │
│ (YOLOv8 + │ (FSM           │ (bbox, HUD,  │ (DataFrame,  │
│ BoT-SORT) │  + debounce    │  legend for  │  statistics  │
│           │  + IoU)        │  N tables)   │  per table)  │
└───────────┴────────────────┴──────────────┴──────────────┘
```

### Multi-table support

The system simultaneously tracks **all 4 tables** in the frame. Each table has its own `TableStateTracker` (finite state machine), but person detection (YOLO) runs once per frame — results are shared across trackers by IoU match with their ROI.

### Classes

- **PersonDetector** — YOLOv8n wrapper with BoT-SORT tracking. Each person gets a unique `track_id`. Graceful fallback to plain detection if tracking fails.

- **TableStateTracker** — per-table finite state machine with:
  - **IoU filtering** instead of naive "center of bbox in ROI" (intersection-over-detection ≥ 25%, or lower-body check for seated persons)
  - **Debounce** (10 frames) to eliminate false triggers
  - **Noise filtering** — brief presence (< 3 sec) is ignored as a false positive
  - **Person ID tracking** in the table zone

- **OverlayRenderer** — draws semi-transparent ROI fill, person bboxes with track IDs, HUD status, state legend.

- **ReportGenerator** — builds DataFrame and statistics per table + overall summary.

---

## Event Detection Logic

```
              ┌───────────┐
     empty    │   EMPTY   │ ◄──── initial state
              └─────┬─────┘
     person         │
     detected       │ (IoU with ROI ≥ threshold, debounce 10 frames)
                    ▼
              ┌───────────┐  APPROACH_DURATION (2 sec)
              │ APPROACH  │ ──────────────────────────► ┌──────────┐
              └───────────┘                             │ OCCUPIED │
                                                        └────┬─────┘
                                               left ROI  │    ↑ filter: if
                                                          ▼    │ < 3 sec →
                                               ┌───────────┐  │ rollback
                                               │   EMPTY   │──┘
                                               └───────────┘
```

**ROI hit criterion:** Combination of IoU (Intersection over Union) and IoD (Intersection over Detection area). More robust than center-of-bbox check — correctly handles people at table edges and large seated persons (checks lower half of bbox separately).

**Pass-through filtering:** If a table was "occupied" for less than 3 seconds — the event is treated as a false positive and rolled back retroactively.

---

## Selected Video and Tables

- **Video:** `видео 1.mp4` — restaurant hall security camera (top-down ~45° angle, 2560×1440)
- **Camera:** Static, ceiling-mounted

### Preset Zones (ROI)

| Table | ROI (x,y,w,h) | Location |
|---|---|---|
| Table 1 | `540,190,380,270` | Upper left, near yellow partition |
| Table 2 | `890,240,360,270` | Central white table |
| Table 3 | `630,680,1080,700` | Large front table (foreground) |
| Table 4 | `1550,150,400,300` | Upper right, near wall |

ROI positions were determined manually by examining the first frame. To adjust interactively, use:
```bash
python roi_helper.py --video "видео 1.mp4" --interactive
```

---

## Visualization

| ROI fill color | State | Description |
|---|---|---|
| Green | EMPTY | Table is free |
| Orange | APPROACH | Person just arrived (≤ 2 sec) |
| Red | OCCUPIED | Sustained presence |

Additionally:
- Thin yellow borders — all detected persons in frame
- Thick cyan borders — persons within any table zone
- `#ID` — unique tracking ID above each person
- HUD (top-left): elapsed time, person count, total events
- State legend (bottom-right)
- Each table labeled with its current state

---

## Results

**Video:** `видео 1.mp4` (≈15 min, 18 066 frames @ 20 fps)

### Per-table statistics — delay between table becoming empty and next person approaching

| Table | Approaches | Mean delay | Median delay | Min | Max |
|---|---|---|---|---|---|
| Table 1 (near partition) | 10 | 64.7 sec | 10.1 sec | 0.8 sec | 229.6 sec |
| Table 2 (central) | 1 | — | — | — | — |
| Table 3 (large front) | 9 | **2.7 sec** | **1.4 sec** | 0.5 sec | 12.3 sec |
| Table 4 (right wall) | 8 | 22.5 sec | 18.7 sec | 1.2 sec | 59.2 sec |

**Overall (all tables, 24 observations):**
- Mean: **31.7 sec**
- Median: **8.2 sec**
- Min: 0.50 sec · Max: 229.6 sec

> Table 3 (large foreground table) is the most active with the fastest turnaround: median wait of just 1.4 sec. Table 4 (upper-right corner) has consistent moderate activity with a 22.5 sec mean. Table 1's high mean is driven by two long idle gaps (229 sec and 171 sec) between sittings. Table 2 had only one occupancy event in this recording.

---

## Problematic Frame Example

![Problematic frame](problem_frame.jpg)

**Problem illustrated:** Person is detected inside the table ROI (yellow bounding box visible), but table state remains `EMPTY` — the debounce window (10 frames, 0.5 sec) has not yet elapsed. This prevents spurious triggers from people passing by. **Solution:** debounce (10 frames) + minimum presence filter (< 3 sec = noise, rolled back retroactively).

---

## Output Files

| File | Description |
|---|---|
| `output.mp4` | Video with all-table visualization (H.264, ffmpeg-compressed) |
| `report.txt` | Event log + statistics per table + overall summary |
| `problem_frame.jpg` | Screenshot of a problematic frame (multiple overlapping persons) |
| `empty_frame.jpg` | Screenshot of an empty table state |

---

## Project Structure

```
DODO/
├── main.py              # Main script (multi-table, OOP)
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── .gitignore
├── yolov8n.pt           # YOLOv8n model weights
├── видео 1.mp4          # Input video
├── output.mp4           # Generated output video
├── report.txt           # Generated analytics report
├── problem_frame.jpg    # Generated screenshot
└── empty_frame.jpg      # Generated screenshot
```

---

## Dependencies

```
ultralytics>=8.0.0
opencv-python>=4.8.0
pandas>=2.0.0
numpy>=1.24.0
lap>=0.5.12
```

Install: `pip install -r requirements.txt`
