# -*- coding: utf-8 -*-
"""School CCTV Edge Pipeline (LVM + VLM + VLA in one script).

Dependencies:
  pip install ultralytics opencv-python
Optional VLM backend:
  pip install transformers accelerate

Optional environment variables:
  CCTV_WEBHOOK_URL
  SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASS, SMTP_TO, SMTP_FROM
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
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
BAG_CLASSES = {"backpack", "handbag", "suitcase"}


@dataclass
class PipelineConfig:
    source: str
    camera_backend: str
    model_path: str
    seg_model_path: str
    seg_conf: float
    cls_model_path: str
    cls_topk: int
    conf: float
    iou: float
    line_y_ratio: float
    direction_in: str
    restricted_zone: Tuple[float, float, float, float]
    loiter_seconds: int
    save_dir: str
    snapshot_interval_sec: float
    vision_log_path: str
    vision_webhook_interval_sec: float
    caption_interval_sec: float
    caption_log_path: str
    max_frames: int
    show: bool
    window_scale: float
    vlm_backend: str
    vlm_model_id: str
    vlm_interactive: bool
    qa_log_path: str
    webhook_url: str
    smtp_host: str
    smtp_port: int
    smtp_user: str
    smtp_password: str
    smtp_to: str
    smtp_from: str
    gate_close_hour: int
    gate_close_minute: int
    loiter_after_close_sec: int
    bag_mismatch_threshold: int
    campus_zone_ratio: Tuple[float, float, float, float]
    action_cooldown_sec: int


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


def open_capture(source: str, backend: str) -> cv2.VideoCapture:
    src = parse_source(source)
    if isinstance(src, int):
        if backend == "dshow":
            return cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if backend == "msmf":
            return cv2.VideoCapture(src, cv2.CAP_MSMF)
        if backend == "any":
            return cv2.VideoCapture(src)
        if backend == "auto":
            cap = cv2.VideoCapture(src)
            if cap.isOpened():
                return cap
            if os.name == "nt":
                return cv2.VideoCapture(src, cv2.CAP_DSHOW)
            return cap
    return cv2.VideoCapture(src)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def parse_ratio_box(value: str, default: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    if not value:
        return default
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 4:
        return default
    try:
        return tuple(float(p) for p in parts)
    except ValueError:
        return default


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


def append_jsonl(path: str, payload: Dict) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def write_json(path: str, payload: Dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def post_webhook(url: str, payload: Dict) -> None:
    if not url:
        return
    try:
        import urllib.request

        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(request, timeout=5)
    except Exception:
        pass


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
    y = 22
    for line in info_lines:
        cv2.putText(overlay, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y += 22
    return overlay


def color_for_class(name: str) -> Tuple[int, int, int]:
    value = abs(hash(name)) % 255
    return (int((value * 3) % 255), int((value * 7) % 255), int((value * 11) % 255))


def draw_detections(frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
    overlay = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        label = det["class"]
        conf = det.get("conf")
        if conf is not None:
            label = f"{label} {conf:.2f}"
        color = color_for_class(det["class"])
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        cv2.putText(overlay, label, (x1, max(10, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return overlay


def draw_instance_masks(frame: np.ndarray, masks: List[np.ndarray], classes: List[str], alpha: float = 0.45) -> np.ndarray:
    if not masks:
        return frame
    overlay = frame.copy()
    for mask, class_name in zip(masks, classes):
        color = np.array(color_for_class(class_name), dtype=np.float32)
        if mask.dtype != bool:
            mask = mask > 0.5
        overlay[mask] = (overlay[mask].astype(np.float32) * (1 - alpha) + color * alpha).astype(np.uint8)
    return overlay


def extract_classification(results, names, topk: int) -> Dict:
    if not results:
        return {}
    probs = results[0].probs
    if probs is None:
        return {}
    topk = max(1, min(topk, len(names) if hasattr(names, "__len__") else topk))
    if hasattr(probs, "top5"):
        idxs = list(probs.top5[:topk])
        confs = list(getattr(probs, "top5conf", [])[:topk])
    else:
        values = probs.data.cpu().numpy() if hasattr(probs, "data") else np.array(probs)
        idxs = list(np.argsort(values)[::-1][:topk])
        confs = list(values[idxs])
    if not confs:
        confs = [0.0] * len(idxs)
    topk_list = []
    for idx, conf in zip(idxs, confs):
        topk_list.append({"class": class_name_for(names, int(idx)), "conf": float(conf)})
    top1 = topk_list[0] if topk_list else {}
    return {"top1": top1, "topk": topk_list}


def extract_segmentation(results, names, frame_shape: Tuple[int, int]) -> Tuple[List[Dict], Dict, List[np.ndarray], List[str]]:
    if not results:
        return [], {}, [], []
    result = results[0]
    if result.masks is None or result.boxes is None:
        return [], {}, [], []
    masks = result.masks.data
    boxes = result.boxes
    if masks is None or boxes is None:
        return [], {}, [], []
    masks_np = masks.cpu().numpy()
    instance_segments: List[Dict] = []
    semantic_areas: Dict[str, int] = {}
    mask_list: List[np.ndarray] = []
    mask_classes: List[str] = []

    for i, mask in enumerate(masks_np):
        mask_bool = mask > 0.5
        area = int(mask_bool.sum())
        cls_id = int(boxes.cls[i].item()) if boxes.cls is not None else -1
        class_name = class_name_for(names, cls_id)
        conf = float(boxes.conf[i].item()) if boxes.conf is not None else None
        xyxy = boxes.xyxy[i].tolist() if boxes.xyxy is not None else None
        instance_segments.append(
            {
                "class": class_name,
                "conf": conf,
                "bbox": xyxy,
                "area_px": area,
            }
        )
        semantic_areas[class_name] = semantic_areas.get(class_name, 0) + area
        mask_list.append(mask_bool)
        mask_classes.append(class_name)

    total_pixels = int(frame_shape[0] * frame_shape[1])
    semantic = {cls: (area / total_pixels) for cls, area in semantic_areas.items()} if total_pixels > 0 else {}
    return instance_segments, semantic, mask_list, mask_classes


def summarize_state_for_caption(state: Dict) -> str:
    counts = state.get("counts", {})
    current = state.get("current", {})
    return (
        f"People in/out: {counts.get('people_in', 0)}/{counts.get('people_out', 0)}. "
        f"Bags in/out: {counts.get('bags_in', 0)}/{counts.get('bags_out', 0)}. "
        f"Current people: {current.get('people', 0)}."
    )


class MockVlmEngine:
    def answer(self, question: str, state: Dict) -> str:
        q = question.lower().strip()
        counts = state.get("counts", {})
        loiter = state.get("loitering", {}).get("active", [])
        vehicles = state.get("vehicles", [])
        classification = state.get("classification", {})
        caption = state.get("caption")

        if "caption" in q:
            return caption or "No caption available."

        if "classify" in q or "classification" in q:
            top1 = classification.get("top1", {})
            if top1:
                return f"Top class: {top1.get('class')} ({top1.get('conf', 0):.2f})."
            return "No classification available."

        if "segmentation" in q:
            semantic = state.get("semantic_segmentation", {})
            if semantic:
                return f"Semantic coverage: {semantic}."
            return "No segmentation available."

        if "detect" in q or "detection" in q or "objects" in q:
            summary = state.get("detection_summary", {})
            if summary:
                return f"Detections: {summary}."
            return "No detections available."

        if "bags" in q and ("enter" in q or "entered" in q) and ("leave" in q or "exit" in q):
            delta = counts.get("bags_in", 0) - counts.get("bags_out", 0)
            return f"Bags in minus bags out: {delta}."

        if "how many" in q and "people" in q:
            return f"Current people in frame: {state.get('current', {}).get('people', 0)}."

        if "loiter" in q or "restricted" in q:
            if not loiter:
                return "No active loitering detected."
            max_duration = max(item.get("duration_sec", 0) for item in loiter)
            return f"Loitering detected: {len(loiter)} person(s). Max duration: {max_duration:.1f}s."

        if "vehicle" in q and ("occupancy" in q or "people" in q):
            if "plate" in q:
                return "Plate recognition is not enabled in the LVM state."
            track_id = None
            match = re.search(r"\b(\d+)\b", q)
            if match:
                track_id = int(match.group(1))
            if track_id is not None:
                for vehicle in vehicles:
                    if vehicle.get("track_id") == track_id:
                        return f"Vehicle {track_id} occupancy: {vehicle.get('occupancy', 0)}."
                return f"No vehicle with track id {track_id} found."
            if len(vehicles) == 1:
                vehicle = vehicles[0]
                return f"Vehicle {vehicle.get('track_id')} occupancy: {vehicle.get('occupancy', 0)}."
            return "Multiple vehicles tracked. Ask with a track id for occupancy."

        return (
            "I can answer from LVM state. Try: 'How many bags entered but did not leave?' "
            "or 'Is there loitering in the restricted zone?'."
        )

    def caption_frame(self, frame: np.ndarray, state: Dict) -> str:
        return summarize_state_for_caption(state)


class LlavaEngine:
    def __init__(self, model_id: str):
        from transformers import AutoProcessor, LlavaForConditionalGeneration
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = LlavaForConditionalGeneration.from_pretrained(model_id).to(self.device)

    def _build_prompt(self, text: str, include_image: bool) -> str:
        if hasattr(self.processor, "apply_chat_template"):
            content = []
            if include_image:
                content.append({"type": "image"})
            content.append({"type": "text", "text": text})
            messages = [{"role": "user", "content": content}]
            return self.processor.apply_chat_template(messages, add_generation_prompt=True)
        if include_image:
            return f"<image>\n{text}\n"
        return text

    def answer(self, question: str, state: Dict, image_path: Optional[str]) -> str:
        from PIL import Image
        import torch

        text = (
            "You are a school CCTV assistant. Use the JSON state and image to answer. "
            f"State JSON: {json.dumps(state)}\nQuestion: {question}\nAnswer:"
        )
        image = Image.open(image_path).convert("RGB") if image_path and os.path.exists(image_path) else None
        prompt = self._build_prompt(text, include_image=image is not None)
        if image is None:
            inputs = self.processor(text=prompt, return_tensors="pt").to(self.device)
        else:
            inputs = self.processor(text=prompt, images=image, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=128)
        return self.processor.decode(output[0], skip_special_tokens=True)

    def caption_frame(self, frame: np.ndarray, state: Dict) -> str:
        from PIL import Image
        import torch

        text = "Describe the CCTV scene in one concise sentence."
        image = Image.fromarray(frame[:, :, ::-1])
        prompt = self._build_prompt(text, include_image=True)
        inputs = self.processor(text=prompt, images=image, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=64)
        return self.processor.decode(output[0], skip_special_tokens=True)


def build_vlm_engine(config: PipelineConfig):
    if config.vlm_backend == "llava":
        if not config.vlm_model_id:
            raise RuntimeError("Set --vlm-model-id for the LLaVA backend.")
        return LlavaEngine(config.vlm_model_id)
    return MockVlmEngine()


class ActionDispatcher:
    def __init__(
        self,
        actions_path: str,
        webhook_url: str,
        smtp_host: str,
        smtp_port: int,
        smtp_user: str,
        smtp_password: str,
        smtp_to: str,
        smtp_from: str,
        cooldown_sec: int,
    ):
        self.actions_path = actions_path
        self.webhook_url = webhook_url
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.smtp_user = smtp_user
        self.smtp_password = smtp_password
        self.smtp_to = smtp_to
        self.smtp_from = smtp_from or smtp_user
        self.cooldown_sec = cooldown_sec
        self.last_action: Dict[str, float] = {}

    def _cooldown_ok(self, key: str) -> bool:
        now = time.time()
        last_time = self.last_action.get(key, 0.0)
        if now - last_time < self.cooldown_sec:
            return False
        self.last_action[key] = now
        return True

    def _post_webhook(self, payload: Dict) -> None:
        post_webhook(self.webhook_url, payload)

    def _send_email(self, subject: str, body: str) -> None:
        if not (self.smtp_host and self.smtp_to):
            return
        try:
            import smtplib
            from email.mime.text import MIMEText

            message = MIMEText(body)
            message["Subject"] = subject
            message["From"] = self.smtp_from
            message["To"] = self.smtp_to

            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=10) as server:
                server.starttls()
                if self.smtp_user and self.smtp_password:
                    server.login(self.smtp_user, self.smtp_password)
                server.send_message(message)
        except Exception:
            pass

    def dispatch(
        self,
        action_type: str,
        details: Dict,
        notify: bool = False,
        cooldown_key: Optional[str] = None,
        email_subject: Optional[str] = None,
        email_body: Optional[str] = None,
    ) -> None:
        key = cooldown_key or action_type
        if not self._cooldown_ok(key):
            return
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": action_type,
            "details": details,
        }
        append_jsonl(self.actions_path, payload)
        self._post_webhook(payload)
        if notify:
            subject = email_subject or f"CCTV Alert: {action_type}"
            body = email_body or json.dumps(details, indent=2)
            self._send_email(subject, body)

    def send_sms(self, message: str) -> None:
        self.dispatch("send_sms", {"message": message}, notify=False)

    def lock_turnstile(self) -> None:
        self.dispatch("lock_turnstile", {}, notify=True)

    def close_exit_barrier(self) -> None:
        self.dispatch("close_exit_barrier", {}, notify=True)

    def trigger_strobe(self) -> None:
        self.dispatch("trigger_strobe", {}, notify=True)

    def play_pa(self, message: str) -> None:
        self.dispatch("public_address", {"message": message}, notify=False)

    def record_clip(self, reason: str) -> None:
        self.dispatch("record_clip", {"reason": reason}, notify=False)

    def notify_guard(self, message: str) -> None:
        self.dispatch("notify_guard", {"message": message}, notify=True)


def in_zone(center: List[float], frame_size: Dict, zone_ratio: tuple) -> bool:
    width = frame_size.get("width", 1)
    height = frame_size.get("height", 1)
    x1 = width * zone_ratio[0]
    y1 = height * zone_ratio[1]
    x2 = width * zone_ratio[2]
    y2 = height * zone_ratio[3]
    return x1 <= center[0] <= x2 and y1 <= center[1] <= y2


def evaluate_rules(state: Dict, prev_state: Dict, dispatcher: ActionDispatcher, config: PipelineConfig) -> None:
    counts = state.get("counts", {})
    loiter = state.get("loitering", {}).get("active", [])
    vehicles = state.get("vehicles", [])

    if loiter:
        dispatcher.play_pa("Please leave the restricted area immediately.")
        dispatcher.notify_guard("Restricted zone loitering detected.")
        dispatcher.record_clip("restricted_zone_loitering")

    bag_delta = counts.get("bags_in", 0) - counts.get("bags_out", 0)
    if bag_delta < -config.bag_mismatch_threshold:
        dispatcher.lock_turnstile()
        dispatcher.send_sms("Bag count mismatch near pickup area.")
        dispatcher.notify_guard("Bag mismatch detected. Turnstile locked.")

    prev_vehicles = {v.get("track_id"): v.get("occupancy", 0) for v in prev_state.get("vehicles", [])}
    for vehicle in vehicles:
        track_id = vehicle.get("track_id")
        if track_id is None:
            continue
        prev_occ = prev_vehicles.get(track_id)
        if prev_occ is None:
            continue
        curr_occ = vehicle.get("occupancy", 0)
        if curr_occ < prev_occ and in_zone(vehicle.get("center", [0, 0]), state.get("frame_size", {}), config.campus_zone_ratio):
            dispatcher.close_exit_barrier()
            dispatcher.notify_guard(f"Vehicle {track_id} occupancy dropped from {prev_occ} to {curr_occ}.")
            dispatcher.record_clip("vehicle_occupancy_drop")

    now = datetime.now()
    gate_closed = (now.hour, now.minute) >= (config.gate_close_hour, config.gate_close_minute)
    if gate_closed:
        for entry in loiter:
            if entry.get("duration_sec", 0) >= config.loiter_after_close_sec:
                dispatcher.trigger_strobe()
                dispatcher.record_clip("loitering_after_gate_close")
                dispatcher.notify_guard("Loitering after gate close.")
                break


def start_question_thread(question_queue: queue.Queue, stop_event: threading.Event) -> None:
    def worker() -> None:
        while not stop_event.is_set():
            try:
                question = input("Question (or 'quit'): ").strip()
            except EOFError:
                break
            if question.lower() in {"quit", "exit"}:
                stop_event.set()
                break
            if question:
                question_queue.put(question)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()


def parse_args() -> PipelineConfig:
    parser = argparse.ArgumentParser(description="School CCTV Edge Pipeline")
    parser.add_argument("--source", default="0", help="Camera index or video file path")
    parser.add_argument(
        "--camera-backend",
        default="auto",
        choices=["auto", "dshow", "msmf", "any"],
        help="Camera backend (Windows: dshow is most stable)",
    )
    parser.add_argument("--model", default="yolov8n.pt", help="YOLOv8 model path")
    parser.add_argument("--seg-model", default="yolov8n-seg.pt", help="YOLOv8 segmentation model path")
    parser.add_argument("--seg-conf", type=float, default=0.25, help="Segmentation confidence threshold")
    parser.add_argument("--cls-model", default="yolov8n-cls.pt", help="YOLOv8 classification model path")
    parser.add_argument("--cls-topk", type=int, default=5, help="Classification top-k outputs")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IOU threshold")
    parser.add_argument("--line-y", type=float, default=0.55, help="Line crossing Y ratio")
    parser.add_argument("--direction-in", default="top_to_bottom", help="Line crossing direction")
    parser.add_argument("--restricted-zone", default="0.05,0.05,0.45,0.45", help="Restricted zone ratio box")
    parser.add_argument("--loiter-seconds", type=int, default=30, help="Loitering threshold in seconds")
    parser.add_argument("--save-dir", default="artifacts", help="Output folder")
    parser.add_argument("--snapshot-interval", type=float, default=1.0, help="Snapshot interval in seconds")
    parser.add_argument("--vision-log", default="artifacts/vision_outputs.jsonl", help="Vision output log path")
    parser.add_argument("--vision-webhook-interval", type=float, default=1.0, help="Vision webhook interval in seconds")
    parser.add_argument("--caption-interval", type=float, default=0.0, help="Caption interval in seconds (0 = every frame)")
    parser.add_argument("--caption-log", default="artifacts/vlm_captions.jsonl", help="Caption log path")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = unlimited)")
    parser.add_argument("--show", action="store_true", help="Show live overlay window")
    parser.add_argument("--window-scale", type=float, default=1.5, help="Display window scale factor")

    parser.add_argument("--vlm-backend", default="mock", choices=["mock", "llava"], help="VLM backend")
    parser.add_argument("--vlm-model-id", default="", help="Local LLaVA model id or path")
    parser.add_argument("--vlm-interactive", action="store_true", help="Enable interactive Q and A")
    parser.add_argument("--qa-log", default="artifacts/vlm_qa.jsonl", help="VLM Q and A log path")

    parser.add_argument("--webhook-url", default=os.getenv("CCTV_WEBHOOK_URL", ""), help="Webhook URL for alerts")
    parser.add_argument("--smtp-host", default=os.getenv("SMTP_HOST", ""), help="SMTP host")
    parser.add_argument("--smtp-port", type=int, default=int(os.getenv("SMTP_PORT", "587")), help="SMTP port")
    parser.add_argument("--smtp-user", default=os.getenv("SMTP_USER", ""), help="SMTP user")
    parser.add_argument("--smtp-pass", default=os.getenv("SMTP_PASS", ""), help="SMTP password")
    parser.add_argument("--smtp-to", default=os.getenv("SMTP_TO", ""), help="SMTP recipient")
    parser.add_argument("--smtp-from", default=os.getenv("SMTP_FROM", ""), help="SMTP from")

    parser.add_argument("--gate-close-hour", type=int, default=18, help="Gate close hour (0-23)")
    parser.add_argument("--gate-close-minute", type=int, default=0, help="Gate close minute")
    parser.add_argument("--loiter-after-close", type=int, default=60, help="Loiter seconds after close")
    parser.add_argument("--bag-mismatch", type=int, default=1, help="Bag mismatch threshold")
    parser.add_argument("--campus-zone", default="0.2,0.2,0.8,0.8", help="Campus zone ratio box")
    parser.add_argument("--action-cooldown", type=int, default=10, help="Cooldown between same alerts")

    args = parser.parse_args()

    return PipelineConfig(
        source=args.source,
        camera_backend=args.camera_backend,
        model_path=args.model,
        seg_model_path=args.seg_model,
        seg_conf=args.seg_conf,
        cls_model_path=args.cls_model,
        cls_topk=args.cls_topk,
        conf=args.conf,
        iou=args.iou,
        line_y_ratio=args.line_y,
        direction_in=args.direction_in,
        restricted_zone=parse_ratio_box(args.restricted_zone, (0.05, 0.05, 0.45, 0.45)),
        loiter_seconds=args.loiter_seconds,
        save_dir=args.save_dir,
        snapshot_interval_sec=args.snapshot_interval,
        vision_log_path=args.vision_log,
        vision_webhook_interval_sec=args.vision_webhook_interval,
        caption_interval_sec=args.caption_interval,
        caption_log_path=args.caption_log,
        max_frames=args.max_frames,
        show=args.show,
        window_scale=args.window_scale,
        vlm_backend=args.vlm_backend,
        vlm_model_id=args.vlm_model_id,
        vlm_interactive=args.vlm_interactive,
        qa_log_path=args.qa_log,
        webhook_url=args.webhook_url,
        smtp_host=args.smtp_host,
        smtp_port=args.smtp_port,
        smtp_user=args.smtp_user,
        smtp_password=args.smtp_pass,
        smtp_to=args.smtp_to,
        smtp_from=args.smtp_from,
        gate_close_hour=args.gate_close_hour,
        gate_close_minute=args.gate_close_minute,
        loiter_after_close_sec=args.loiter_after_close,
        bag_mismatch_threshold=args.bag_mismatch,
        campus_zone_ratio=parse_ratio_box(args.campus_zone, (0.2, 0.2, 0.8, 0.8)),
        action_cooldown_sec=args.action_cooldown,
    )


def run_pipeline(config: PipelineConfig) -> None:
    if not ULTRALYTICS_AVAILABLE:
        raise RuntimeError(f"ultralytics is required. Import error: {YOLO_IMPORT_ERROR}")

    ensure_dir(config.save_dir)
    if os.path.dirname(config.vision_log_path):
        ensure_dir(os.path.dirname(config.vision_log_path))
    if os.path.dirname(config.caption_log_path):
        ensure_dir(os.path.dirname(config.caption_log_path))
    state_path = os.path.join(config.save_dir, "lvm_state.json")
    events_path = os.path.join(config.save_dir, "lvm_events.jsonl")
    frame_path = os.path.join(config.save_dir, "frame_latest.jpg")
    actions_path = os.path.join(config.save_dir, "vla_actions.jsonl")
    vision_log_path = config.vision_log_path
    caption_log_path = config.caption_log_path

    model = YOLO(config.model_path)
    names = model.names
    seg_model = YOLO(config.seg_model_path)
    seg_names = seg_model.names
    cls_model = YOLO(config.cls_model_path)
    cls_names = cls_model.names

    cap = open_capture(config.source, config.camera_backend)
    if not cap.isOpened():
        raise RuntimeError("Unable to open video source. Try --camera-backend dshow on Windows.")

    track_states: Dict[int, TrackState] = {}
    counters = CounterState()
    vehicle_occupancy: Dict[int, int] = {}
    last_snapshot = 0.0
    last_vision_log = 0.0
    last_vision_webhook = 0.0
    last_caption_time = 0.0
    last_caption_text = ""
    frame_index = 0
    prev_state: Dict = {}
    window_initialized = False

    dispatcher = ActionDispatcher(
        actions_path=actions_path,
        webhook_url=config.webhook_url,
        smtp_host=config.smtp_host,
        smtp_port=config.smtp_port,
        smtp_user=config.smtp_user,
        smtp_password=config.smtp_password,
        smtp_to=config.smtp_to,
        smtp_from=config.smtp_from,
        cooldown_sec=config.action_cooldown_sec,
    )

    vlm_engine = build_vlm_engine(config)
    question_queue: "queue.Queue[str]" = queue.Queue()
    stop_event = threading.Event()

    if config.vlm_interactive:
        start_question_thread(question_queue, stop_event)

    dshow_fallback_used = False
    while True:
        if stop_event.is_set():
            break

        ret, frame = cap.read()
        if not ret:
            if os.name == "nt" and config.camera_backend != "dshow" and not dshow_fallback_used:
                cap.release()
                cap = open_capture(config.source, "dshow")
                dshow_fallback_used = True
                continue
            break

        frame_index += 1
        now = time.time()
        height, width = frame.shape[:2]
        if config.show and not window_initialized:
            cv2.namedWindow("CCTV LVM", cv2.WINDOW_NORMAL)
            scale = max(0.5, min(config.window_scale, 4.0))
            cv2.resizeWindow("CCTV LVM", int(width * scale), int(height * scale))
            window_initialized = True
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
                conf = float(box.conf.item()) if box.conf is not None else None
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
                        "conf": conf,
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
                    append_jsonl(events_path, {"timestamp": now, "type": "person_in", "track_id": track_id})
                elif direction == "out" and class_name == PERSON_CLASS:
                    counters.people_out += 1
                    append_jsonl(events_path, {"timestamp": now, "type": "person_out", "track_id": track_id})
                elif direction == "in" and class_name in BAG_CLASSES:
                    counters.bags_in += 1
                    append_jsonl(
                        events_path,
                        {"timestamp": now, "type": "bag_in", "track_id": track_id, "class": class_name},
                    )
                elif direction == "out" and class_name in BAG_CLASSES:
                    counters.bags_out += 1
                    append_jsonl(
                        events_path,
                        {"timestamp": now, "type": "bag_out", "track_id": track_id, "class": class_name},
                    )
            state.last_side = side

            if class_name == PERSON_CLASS:
                if in_box(center, restricted_box):
                    if state.restricted_since is None:
                        state.restricted_since = now
                    duration = now - state.restricted_since
                    if duration >= config.loiter_seconds:
                        loitering_active.append({"track_id": track_id, "duration_sec": duration})
                        if not state.loitering_reported:
                            append_jsonl(
                                events_path,
                                {"timestamp": now, "type": "loitering", "track_id": track_id, "duration_sec": duration},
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
                    append_jsonl(
                        events_path,
                        {
                            "timestamp": now,
                            "type": "vehicle_occupancy_change",
                            "track_id": track_id,
                            "from": previous,
                            "to": occupancy,
                        },
                    )
                vehicle_occupancy[track_id] = occupancy

        cls_results = cls_model.predict(frame, verbose=False)
        classification = extract_classification(cls_results, cls_names, config.cls_topk)

        seg_results = seg_model.predict(frame, conf=config.seg_conf, iou=config.iou, verbose=False)
        instance_segments, semantic_segments, seg_masks, seg_mask_classes = extract_segmentation(
            seg_results,
            seg_names,
            frame.shape[:2],
        )

        stale_ids = [track_id for track_id, st in track_states.items() if now - st.last_seen > 2.0]
        for track_id in stale_ids:
            track_states.pop(track_id, None)

        detection_counts: Dict[str, int] = {}
        for det in detections:
            detection_counts[det["class"]] = detection_counts.get(det["class"], 0) + 1
        detection_summary = {"total": len(detections), "by_class": detection_counts}
        localization = [
            {"class": det["class"], "bbox": det["bbox"], "conf": det.get("conf"), "track_id": det.get("track_id")}
            for det in detections
        ]

        state_payload = {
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
            "classification": classification,
            "detections": detections,
            "localization": localization,
            "detection_summary": detection_summary,
            "instance_segmentation": instance_segments,
            "semantic_segmentation": semantic_segments,
            "model_path": config.model_path,
        }

        should_caption = config.caption_interval_sec <= 0 or (now - last_caption_time) >= config.caption_interval_sec
        if should_caption:
            last_caption_text = vlm_engine.caption_frame(frame, state_payload)
            last_caption_time = now
            append_jsonl(
                caption_log_path,
                {
                    "timestamp": now,
                    "caption": last_caption_text,
                },
            )

        state_payload["caption"] = last_caption_text
        write_json(state_path, state_payload)

        vision_payload = {
            "timestamp": now,
            "classification": classification,
            "detection_summary": detection_summary,
            "localization": localization,
            "instance_segmentation": instance_segments,
            "semantic_segmentation": semantic_segments,
            "caption": last_caption_text,
        }
        if now - last_vision_log >= config.snapshot_interval_sec:
            append_jsonl(vision_log_path, vision_payload)
            last_vision_log = now
        if config.webhook_url and now - last_vision_webhook >= config.vision_webhook_interval_sec:
            post_webhook(config.webhook_url, {"type": "vision_summary", **vision_payload})
            last_vision_webhook = now

        evaluate_rules(state_payload, prev_state, dispatcher, config)
        prev_state = state_payload

        if now - last_snapshot >= config.snapshot_interval_sec:
            cv2.imwrite(frame_path, frame)
            last_snapshot = now

        if config.show:
            overlay = draw_instance_masks(frame, seg_masks, seg_mask_classes)
            overlay = draw_detections(overlay, detections)
            overlay = draw_overlay(
                overlay,
                line_y,
                restricted_box,
                counters,
                current_people,
                current_bags,
                loitering_active,
            )
            cv2.imshow("CCTV LVM", overlay)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        try:
            question = question_queue.get_nowait()
        except queue.Empty:
            question = None

        if question:
            if config.vlm_backend == "llava":
                answer = vlm_engine.answer(question, state_payload, frame_path)
            else:
                answer = vlm_engine.answer(question, state_payload)
            append_jsonl(
                config.qa_log_path,
                {
                    "timestamp": time.time(),
                    "question": question,
                    "answer": answer,
                },
            )
            print(answer)

        if config.max_frames and frame_index >= config.max_frames:
            break

    cap.release()
    if config.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_pipeline(parse_args())
