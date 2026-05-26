# -*- coding: utf-8 -*-
"""Large Vision Model (LVM) Demo - School CCTV Edge Pipeline.

One camera feed -> LVM -> structured state and events for VLM/VLA.
Outputs:
- artifacts/lvm_state.json
- artifacts/lvm_events.jsonl
- artifacts/frame_latest.jpg
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO

    ULTRALYTICS_AVAILABLE = True
    YOLO_IMPORT_ERROR = None
except Exception as exc:
    ULTRALYTICS_AVAILABLE = False
    YOLO_IMPORT_ERROR = exc


PERSON_CLASS = "person"
VEHICLE_CLASSES = {"car", "bus", "truck", "motorcycle", "bicycle"}
BAG_CLASSES = {"backpack", "handbag"}


@dataclass
class LvmConfig:
    source: str = "0"
    model_path: str = "yolov8n.pt"
    conf: float = 0.25
    iou: float = 0.45
    line_y_ratio: float = 0.55
    direction_in: str = "top_to_bottom"
    restricted_zone: Tuple[float, float, float, float] = (0.05, 0.05, 0.45, 0.45)
    loiter_seconds: int = 30
    save_dir: str = "artifacts"
    snapshot_interval_sec: float = 1.0
    max_frames: int = 0
    show: bool = False


@dataclass
class TrackState:
    last_side: Optional[str] = None
    last_seen: float = 0.0
    restricted_since: Optional[float] = None
    loitering_reported: bool = False


@dataclass
class CounterState:
    people_in: int = 0
    people_out: int = 0
    bags_in: int = 0
    bags_out: int = 0


def parse_source(value: str):
    return int(value) if value.isdigit() else value


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def side_of_line(center_y: float, line_y: int) -> str:
    return "top" if center_y < line_y else "bottom"


def crossing_direction(prev_side: str, curr_side: str, direction_in: str) -> Optional[str]:
    if prev_side == curr_side:
        return None
    if direction_in == "top_to_bottom":
        return "in" if prev_side == "top" and curr_side == "bottom" else "out"
    return "in" if prev_side == "bottom" and curr_side == "top" else "out"


def in_box(center: Tuple[float, float], box: Tuple[float, float, float, float]) -> bool:
    x, y = center
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2


def class_name_for(names, cls_id: int) -> str:
    if isinstance(names, dict):
        return names.get(cls_id, str(cls_id))
    if isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
        return names[cls_id]
    return str(cls_id)


def append_event(path: str, event_type: str, details: Dict) -> None:
    event = {"timestamp": time.time(), "type": event_type, "details": details}
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")


def write_state(path: str, state: Dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2)


def compute_restricted_zone(frame_shape, zone_ratio):
    height, width = frame_shape[:2]
    x1 = int(width * zone_ratio[0])
    y1 = int(height * zone_ratio[1])
    x2 = int(width * zone_ratio[2])
    y2 = int(height * zone_ratio[3])
    return (x1, y1, x2, y2)


def draw_overlay(
    frame: np.ndarray,
    line_y: int,
    zone_box: Tuple[int, int, int, int],
    counters: CounterState,
    current_people: int,
    current_bags: int,
    loiterers: List[Dict],
) -> np.ndarray:
    overlay = frame.copy()
    cv2.line(overlay, (0, line_y), (overlay.shape[1], line_y), (0, 255, 255), 2)
    x1, y1, x2, y2 = zone_box
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 2)
    info_lines = [
        f"People in/out: {counters.people_in}/{counters.people_out}",
        f"Bags in/out: {counters.bags_in}/{counters.bags_out}",
        f"Current people: {current_people}",
        f"Current bags: {current_bags}",
        f"Loitering: {len(loiterers)}",
    ]
    y = 20
    for line in info_lines:
        cv2.putText(overlay, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y += 22
    return overlay


def run_lvm(config: LvmConfig) -> None:
    if not ULTRALYTICS_AVAILABLE:
        raise RuntimeError(f"ultralytics is required. Import error: {YOLO_IMPORT_ERROR}")

    ensure_dir(config.save_dir)
    state_path = os.path.join(config.save_dir, "lvm_state.json")
    events_path = os.path.join(config.save_dir, "lvm_events.jsonl")
    frame_path = os.path.join(config.save_dir, "frame_latest.jpg")

    model = YOLO(config.model_path)
    names = model.names

    cap = cv2.VideoCapture(parse_source(config.source))
    if not cap.isOpened():
        raise RuntimeError("Unable to open video source.")

    track_states: Dict[int, TrackState] = {}
    counters = CounterState()
    vehicle_occupancy: Dict[int, int] = {}
    last_snapshot = 0.0
    frame_index = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_index += 1
        now = time.time()
        height, width = frame.shape[:2]
        line_y = int(height * config.line_y_ratio)
        restricted_box = compute_restricted_zone(frame.shape, config.restricted_zone)

        results = model.track(
            frame,
            persist=True,
            conf=config.conf,
            iou=config.iou,
            tracker="bytetrack.yaml",
            verbose=False,
        )

        detections = []
        boxes = results[0].boxes if results else None
        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls.item())
                class_name = class_name_for(names, cls_id)
                xyxy = box.xyxy[0].tolist()
                center_x = (xyxy[0] + xyxy[2]) / 2
                center_y = (xyxy[1] + xyxy[3]) / 2
                track_id = int(box.id.item()) if box.id is not None else None
                detections.append(
                    {
                        "class": class_name,
                        "bbox": xyxy,
                        "center": (center_x, center_y),
                        "track_id": track_id,
                    }
                )

        person_centers = [d["center"] for d in detections if d["class"] == PERSON_CLASS]
        current_people = len(person_centers)
        current_bags = len([d for d in detections if d["class"] in BAG_CLASSES])

        loitering_active: List[Dict] = []
        vehicles: List[Dict] = []

        for det in detections:
            class_name = det["class"]
            center = det["center"]
            track_id = det["track_id"]

            if track_id is None:
                continue

            state = track_states.get(track_id)
            if state is None:
                state = TrackState()
                track_states[track_id] = state
            state.last_seen = now

            side = side_of_line(center[1], line_y)
            if state.last_side is not None:
                direction = crossing_direction(state.last_side, side, config.direction_in)
                if direction == "in" and class_name == PERSON_CLASS:
                    counters.people_in += 1
                    append_event(events_path, "person_in", {"track_id": track_id})
                elif direction == "out" and class_name == PERSON_CLASS:
                    counters.people_out += 1
                    append_event(events_path, "person_out", {"track_id": track_id})
                elif direction == "in" and class_name in BAG_CLASSES:
                    counters.bags_in += 1
                    append_event(events_path, "bag_in", {"track_id": track_id, "class": class_name})
                elif direction == "out" and class_name in BAG_CLASSES:
                    counters.bags_out += 1
                    append_event(events_path, "bag_out", {"track_id": track_id, "class": class_name})
            state.last_side = side

            if class_name == PERSON_CLASS:
                if in_box(center, restricted_box):
                    if state.restricted_since is None:
                        state.restricted_since = now
                    duration = now - state.restricted_since
                    if duration >= config.loiter_seconds:
                        loitering_active.append({"track_id": track_id, "duration_sec": duration})
                        if not state.loitering_reported:
                            append_event(
                                events_path,
                                "loitering",
                                {"track_id": track_id, "duration_sec": duration},
                            )
                            state.loitering_reported = True
                else:
                    state.restricted_since = None
                    state.loitering_reported = False

            if class_name in VEHICLE_CLASSES:
                occupancy = sum(1 for center_pt in person_centers if in_box(center_pt, det["bbox"]))
                vehicles.append(
                    {
                        "track_id": track_id,
                        "occupancy": occupancy,
                        "bbox": det["bbox"],
                        "center": det["center"],
                    }
                )
                previous = vehicle_occupancy.get(track_id)
                if previous is not None and previous != occupancy:
                    append_event(
                        events_path,
                        "vehicle_occupancy_change",
                        {"track_id": track_id, "from": previous, "to": occupancy},
                    )
                vehicle_occupancy[track_id] = occupancy

        stale_ids = [track_id for track_id, st in track_states.items() if now - st.last_seen > 2.0]
        for track_id in stale_ids:
            track_states.pop(track_id, None)

        state = {
            "timestamp": now,
            "frame_size": {"width": width, "height": height},
            "counts": {
                "people_in": counters.people_in,
                "people_out": counters.people_out,
                "bags_in": counters.bags_in,
                "bags_out": counters.bags_out,
                "bags_delta": counters.bags_in - counters.bags_out,
            },
            "current": {"people": current_people, "bags": current_bags},
            "line": {"y": line_y, "direction_in": config.direction_in},
            "restricted_zone": {
                "x1": restricted_box[0],
                "y1": restricted_box[1],
                "x2": restricted_box[2],
                "y2": restricted_box[3],
            },
            "loitering": {
                "threshold_sec": config.loiter_seconds,
                "active": loitering_active,
            },
            "vehicles": vehicles,
            "model_path": config.model_path,
        }
        write_state(state_path, state)

        if now - last_snapshot >= config.snapshot_interval_sec:
            cv2.imwrite(frame_path, frame)
            last_snapshot = now

        if config.show:
            overlay = draw_overlay(
                frame,
                line_y,
                restricted_box,
                counters,
                current_people,
                current_bags,
                loitering_active,
            )
            cv2.imshow("LVM", overlay)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if config.max_frames and frame_index >= config.max_frames:
            break

    cap.release()
    if config.show:
        cv2.destroyAllWindows()


def parse_args() -> LvmConfig:
    parser = argparse.ArgumentParser(description="School CCTV LVM pipeline")
    parser.add_argument("--source", default="0", help="Camera index or video file path")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLOv8 model path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IOU threshold")
    parser.add_argument("--line-y", type=float, default=0.55, help="Line crossing Y ratio")
    parser.add_argument("--direction-in", default="top_to_bottom", help="Line crossing direction")
    parser.add_argument("--loiter-seconds", type=int, default=30, help="Loitering threshold in seconds")
    parser.add_argument("--save-dir", default="artifacts", help="Output folder")
    parser.add_argument("--snapshot-interval", type=float, default=1.0, help="Snapshot interval in seconds")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = unlimited)")
    parser.add_argument("--show", action="store_true", help="Show live overlay window")
    args = parser.parse_args()

    return LvmConfig(
        source=args.source,
        model_path=args.model,
        conf=args.conf,
        iou=args.iou,
        line_y_ratio=args.line_y,
        direction_in=args.direction_in,
        loiter_seconds=args.loiter_seconds,
        save_dir=args.save_dir,
        snapshot_interval_sec=args.snapshot_interval,
        max_frames=args.max_frames,
        show=args.show,
    )


if __name__ == "__main__":
    config = parse_args()
    run_lvm(config)

