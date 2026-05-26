# School CCTV Edge Pipeline

One camera feed -> LVM (vision) + VLM (language) + VLA (actions) in a single script.

## What it does
- Captures live video from a webcam or camera.
- Runs object detection, localization, instance segmentation, semantic segmentation, and image classification.
- Tracks people/vehicles/bags and computes in/out counts, loitering, and vehicle occupancy.
- Answers guard questions (VLM) and generates captions.
- Triggers action rules (VLA) and sends webhook/SMTP alerts.

## Requirements
- Python 3.10+ recommended
- Windows, Linux, or macOS

## Installation guide
1) Create and activate a virtual environment (Windows PowerShell):
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Upgrade pip:
```
python -m pip install --upgrade pip
```

3) Install required libraries:
```
pip install ultralytics opencv-python
```

4) Optional (VLM LLaVA backend):
```
pip install transformers accelerate
```

5) Optional (download models in advance):
```
pip install huggingface_hub
huggingface-cli download llava-hf/llava-1.5-7b-hf
```

Notes:
- If you previously installed opencv-python-headless, uninstall it and install opencv-python for GUI windows.
- On Windows, use --camera-backend dshow if MSMF fails.

Minimal install:
```
pip install ultralytics opencv-python
```

Optional VLM (LLaVA):
```
pip install transformers accelerate
```

## Quick start
Basic (fast, no heavy VLM):
```
python school_cctv_pipeline.py --source 0 --show --vlm-backend mock
```

With interactive Q/A:
```
python school_cctv_pipeline.py --source 0 --show --vlm-interactive --vlm-backend mock
```

With LLaVA (heavy):
```
python school_cctv_pipeline.py --source 0 --show --vlm-interactive --vlm-backend llava --vlm-model-id "llava-hf/llava-1.5-7b-hf" --caption-interval 5
```

Windows camera backend (recommended if MSMF fails):
```
python school_cctv_pipeline.py --source 0 --camera-backend dshow --show
```

## Outputs (default: artifacts/)
- lvm_state.json
- lvm_events.jsonl
- vision_outputs.jsonl
- vlm_captions.jsonl
- vlm_qa.jsonl
- vla_actions.jsonl
- frame_latest.jpg

## Example questions (when --vlm-interactive is on)
- "How many people are in the frame?"
- "How many bags entered but did not leave?"
- "Is there loitering in the restricted zone?"
- "What is the vehicle occupancy?"
- "Show detections summary."
- "What is the classification?"
- "Show semantic segmentation."
- "Give a caption."

## Environment variables
These are optional. You can also pass values by CLI flags.
- CCTV_WEBHOOK_URL
- SMTP_HOST
- SMTP_PORT
- SMTP_USER
- SMTP_PASS
- SMTP_TO
- SMTP_FROM

## All CLI parameters
All flags are optional; defaults are shown.

### Camera
- --source (default: "0") Camera index or video file path
- --camera-backend (default: auto) Choices: auto, dshow, msmf, any

### Models
- --model (default: yolov8n.pt) Detection model
- --seg-model (default: yolov8n-seg.pt) Segmentation model
- --seg-conf (default: 0.25) Segmentation confidence
- --cls-model (default: yolov8n-cls.pt) Classification model
- --cls-topk (default: 5) Classification top-k results
- --conf (default: 0.25) Detection confidence
- --iou (default: 0.45) IOU threshold

### LVM logic
- --line-y (default: 0.55) Line crossing Y ratio (0-1)
- --direction-in (default: top_to_bottom) Line crossing direction
- --restricted-zone (default: 0.05,0.05,0.45,0.45) Zone box ratios (x1,y1,x2,y2)
- --loiter-seconds (default: 30) Loitering threshold
- --campus-zone (default: 0.2,0.2,0.8,0.8) Campus zone ratio box

### Logging and display
- --save-dir (default: artifacts) Output folder
- --snapshot-interval (default: 1.0) Save frame snapshot interval (sec)
- --vision-log (default: artifacts/vision_outputs.jsonl) Vision log file
- --vision-webhook-interval (default: 1.0) Vision webhook interval (sec)
- --caption-interval (default: 0.0) Caption interval (0 = every frame)
- --caption-log (default: artifacts/vlm_captions.jsonl) Caption log file
- --max-frames (default: 0) Stop after N frames (0 = unlimited)
- --show (default: false) Show live window
- --window-scale (default: 1.5) Window scale factor

### VLM (Q/A and captions)
- --vlm-backend (default: mock) Choices: mock, llava
- --vlm-model-id (default: "") LLaVA model ID or local path
- --vlm-interactive (default: false) Enable console Q/A
- --qa-log (default: artifacts/vlm_qa.jsonl) Q/A log file

### VLA actions and alerts
- --webhook-url (default: env CCTV_WEBHOOK_URL) Webhook for alerts
- --smtp-host (default: env SMTP_HOST) SMTP host
- --smtp-port (default: env SMTP_PORT or 587) SMTP port
- --smtp-user (default: env SMTP_USER) SMTP username
- --smtp-pass (default: env SMTP_PASS) SMTP password
- --smtp-to (default: env SMTP_TO) Email recipient
- --smtp-from (default: env SMTP_FROM) Email sender
- --gate-close-hour (default: 18)
- --gate-close-minute (default: 0)
- --loiter-after-close (default: 60)
- --bag-mismatch (default: 1)
- --action-cooldown (default: 10) Cooldown seconds between same action

## Notes
- LLaVA is heavy; on AMD RX 580 it will usually run on CPU and can be slow.
- For stability on Windows, use --camera-backend dshow.
- To reduce load, increase --caption-interval and consider using --vlm-backend mock.
