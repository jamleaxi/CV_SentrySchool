# -*- coding: utf-8 -*-
"""Sentry-School: AI-Powered Public Safety Pipeline (Simulation).

Based on school_cctv_pipeline.py, extended to implement the Sentry-School
design for Philippine school campus security (TEAM JAAHH).

Key additions over the base pipeline:
  - PersonSession  : anonymized entry/exit sessions with bag fingerprinting
  - SessionManager : full DPA-compliant session lifecycle management
  - Multi-zone     : named restricted zones (Faculty Office, Storage Room, etc.)
  - AlertManager   : severity-tagged alerts (HIGH / MEDIUM / LOW)
  - Taglish SMS    : Philippine-context alert messages for security guards
  - Dashboard HUD  : live overlay showing alert cards by severity
  - Vehicle check  : entry vs exit occupancy mismatch detection
  - Missing bag    : per-person bag comparison at exit
  - Daily counters : entries / exits / still inside

What is NOT implemented (requires real hardware):
  - Thermal camera (vehicle trunk / tinted window detection)
  - Actual SMS dispatch (4G dongle / Semaphore / Smart API)
  - CO2 trunk sensor
  - Real cross-camera re-identification

Dependencies (install once):
  pip install ultralytics opencv-python

Run with webcam:
  python sentry_school_pipeline.py --show

Run with a video file:
  python sentry_school_pipeline.py --source path/to/video.mp4 --show

Run with interactive Q and A:
  python sentry_school_pipeline.py --show --vlm-interactive
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO

    ULTRALYTICS_AVAILABLE = True
    YOLO_IMPORT_ERROR = None
except Exception as exc:
    ULTRALYTICS_AVAILABLE = False
    YOLO_IMPORT_ERROR = exc


# ── Object class constants ────────────────────────────────────────────────────

PERSON_CLASS = "person"
VEHICLE_CLASSES = {"car", "bus", "truck", "motorcycle"}
BAG_CLASSES = {"backpack", "handbag", "suitcase"}


# ── Alert severity ────────────────────────────────────────────────────────────


class AlertSeverity(Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


# BGR colors used on the HUD for each severity level
SEVERITY_COLOR_BGR: Dict[AlertSeverity, Tuple[int, int, int]] = {
    AlertSeverity.HIGH: (0, 0, 200),
    AlertSeverity.MEDIUM: (0, 140, 255),
    AlertSeverity.LOW: (0, 215, 255),
}


# ── Core data structures ──────────────────────────────────────────────────────


@dataclass
class ZoneDefinition:
    """A named region inside the camera frame, expressed as ratio coordinates
    (0.0–1.0) so it scales with any resolution."""

    name: str
    ratio_box: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    restricted: bool = False
    loiter_threshold_sec: int = 300
    color_bgr: Tuple[int, int, int] = (0, 200, 100)


@dataclass
class ZoneVisit:
    zone_name: str
    enter_time: float
    exit_time: Optional[float] = None

    @property
    def duration(self) -> float:
        end = self.exit_time or time.time()
        return end - self.enter_time


@dataclass
class PersonSession:
    """Anonymized record for one person's campus visit.

    Stores only non-identifiable attributes per DPA of 2012 compliance:
    no face image or real name is kept inside this object.
    """

    anon_id: str                               # Person_001, Person_002, …
    track_id: int                              # YOLO tracker id (internal only)
    entry_time: float
    entry_bag: Optional[str] = None            # bag class seen on entry
    zone_visits: List[ZoneVisit] = field(default_factory=list)
    current_zone: Optional[str] = None
    current_zone_entry: Optional[float] = None
    loitering_alerted: Dict[str, bool] = field(default_factory=dict)
    exited: bool = False
    exit_time: Optional[float] = None
    exit_bag: Optional[str] = None
    confidential: bool = False                 # True after 1-hour DPA purge window


@dataclass
class VehicleSession:
    """Session record for a vehicle observed at the gate."""

    anon_id: str                               # Vehicle_001, Vehicle_002, …
    track_id: int
    entry_time: float
    entry_occupancy: int
    exit_occupancy: Optional[int] = None
    mismatch_alerted: bool = False


@dataclass
class AlertRecord:
    """A single security alert with severity and Taglish SMS text."""

    severity: AlertSeverity
    alert_type: str
    message: str            # English description for the dashboard
    taglish_sms: str        # Short Taglish message for the guard's phone
    timestamp: float
    details: Dict
    acknowledged: bool = False


@dataclass
class TrackState:
    """Tracks which side of the entry/exit line a detected object is on."""

    last_side: Optional[str] = None
    last_seen: float = 0.0


@dataclass
class CounterState:
    people_in: int = 0
    people_out: int = 0
    bags_in: int = 0
    bags_out: int = 0
    vehicles_in: int = 0
    vehicles_out: int = 0


@dataclass
class DailyCounter:
    """Resets itself at midnight automatically."""

    entries: int = 0
    exits: int = 0
    date: str = ""

    def tick(self) -> None:
        today = datetime.now().strftime("%Y-%m-%d")
        if self.date != today:
            self.entries = 0
            self.exits = 0
            self.date = today


# ── Session lifecycle manager ─────────────────────────────────────────────────


class SessionManager:
    """Manages the full lifecycle of person and vehicle sessions.

    Person lifecycle (mirrors Figure 1 from the document):
      1. Person crosses entry line  → open_person_session()
      2. Person moves through zones → update_zone() + loitering check
      3. Person crosses exit line   → close_person_session()
      4. 1 hour after exit          → mark_confidential_expired() (DPA §13)
    """

    def __init__(self, events_path: str) -> None:
        self.events_path = events_path
        self._person_counter = 0
        self._vehicle_counter = 0
        self.active_sessions: Dict[int, PersonSession] = {}
        self.vehicle_sessions: Dict[int, VehicleSession] = {}
        self.closed_sessions: List[PersonSession] = []

    def _next_person_id(self) -> str:
        self._person_counter += 1
        return f"Person_{self._person_counter:03d}"

    def _next_vehicle_id(self) -> str:
        self._vehicle_counter += 1
        return f"Vehicle_{self._vehicle_counter:03d}"

    def _log(self, event_type: str, details: Dict) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": event_type,
            **details,
        }
        with open(self.events_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    def open_person_session(self, track_id: int, bag_class: Optional[str]) -> PersonSession:
        session = PersonSession(
            anon_id=self._next_person_id(),
            track_id=track_id,
            entry_time=time.time(),
            entry_bag=bag_class,
        )
        self.active_sessions[track_id] = session
        self._log("session_open", {
            "anon_id": session.anon_id,
            "track_id": track_id,
            "entry_bag": bag_class,
        })
        return session

    def close_person_session(self, track_id: int, exit_bag: Optional[str]) -> Optional[PersonSession]:
        session = self.active_sessions.pop(track_id, None)
        if session is None:
            return None
        session.exited = True
        session.exit_time = time.time()
        session.exit_bag = exit_bag
        # Close the current zone visit if open
        if session.zone_visits and session.zone_visits[-1].exit_time is None:
            session.zone_visits[-1].exit_time = session.exit_time
        self.closed_sessions.append(session)
        self._log("session_close", {
            "anon_id": session.anon_id,
            "track_id": track_id,
            "entry_bag": session.entry_bag,
            "exit_bag": exit_bag,
            "duration_sec": session.exit_time - session.entry_time,
        })
        return session

    def update_zone(self, track_id: int, new_zone: Optional[str], now: float) -> None:
        """Called every frame to update which zone a person is in."""
        session = self.active_sessions.get(track_id)
        if session is None:
            return
        if session.current_zone == new_zone:
            return  # no change, dwell time keeps accumulating
        # Close the previous zone visit
        if session.current_zone is not None and session.zone_visits:
            session.zone_visits[-1].exit_time = now
        # Clear loitering flag for the zone we just left
        if session.current_zone in session.loitering_alerted:
            session.loitering_alerted.pop(session.current_zone)
        # Open the new zone visit
        if new_zone is not None:
            session.zone_visits.append(ZoneVisit(zone_name=new_zone, enter_time=now))
        session.current_zone = new_zone
        session.current_zone_entry = now if new_zone else None

    def open_vehicle_session(self, track_id: int, occupancy: int) -> VehicleSession:
        session = VehicleSession(
            anon_id=self._next_vehicle_id(),
            track_id=track_id,
            entry_time=time.time(),
            entry_occupancy=occupancy,
        )
        self.vehicle_sessions[track_id] = session
        self._log("vehicle_entry", {
            "anon_id": session.anon_id,
            "track_id": track_id,
            "entry_occupancy": occupancy,
        })
        return session

    def mark_confidential_expired(self) -> None:
        """Marks sessions older than 1 hour as confidential (DPA data lifecycle)."""
        cutoff = time.time() - 3600
        for s in self.closed_sessions:
            if not s.confidential and s.exit_time and s.exit_time < cutoff:
                s.confidential = True

    def get_still_inside(self) -> int:
        return len(self.active_sessions)


# ── Alert manager ─────────────────────────────────────────────────────────────


class AlertManager:
    """Collects, deduplicates, and stores severity-tagged security alerts."""

    def __init__(self, alerts_path: str, cooldown_sec: int = 60) -> None:
        self.alerts_path = alerts_path
        self.cooldown_sec = cooldown_sec
        self.active_alerts: List[AlertRecord] = []
        self._last_fired: Dict[str, float] = {}

    def _cooldown_ok(self, key: str) -> bool:
        now = time.time()
        if now - self._last_fired.get(key, 0.0) < self.cooldown_sec:
            return False
        self._last_fired[key] = now
        return True

    def fire(
        self,
        severity: AlertSeverity,
        alert_type: str,
        message: str,
        taglish_sms: str,
        details: Dict,
        cooldown_key: Optional[str] = None,
    ) -> Optional[AlertRecord]:
        key = cooldown_key or f"{alert_type}_{details.get('anon_id', '')}"
        if not self._cooldown_ok(key):
            return None
        record = AlertRecord(
            severity=severity,
            alert_type=alert_type,
            message=message,
            taglish_sms=taglish_sms,
            timestamp=time.time(),
            details=details,
        )
        self.active_alerts.append(record)
        # Keep the 30 most recent alerts in memory
        if len(self.active_alerts) > 30:
            self.active_alerts = self.active_alerts[-30:]
        with open(self.alerts_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "severity": severity.value,
                "type": alert_type,
                "message": message,
                "taglish_sms": taglish_sms,
                "details": details,
            }) + "\n")
        return record

    # ── Convenience fire methods for each alert type ──────────────────────────

    def fire_loitering(
        self, session: PersonSession, zone: str, duration_sec: float
    ) -> Optional[AlertRecord]:
        mins = int(duration_sec // 60)
        secs = int(duration_sec % 60)
        dur_str = f"{mins}m {secs}s" if mins > 0 else f"{secs}s"
        return self.fire(
            severity=AlertSeverity.HIGH,
            alert_type="loitering",
            message=f"Loitering – {zone}: {session.anon_id}, {dur_str}. No appointment.",
            taglish_sms=(
                f"ALERT: {zone} – {session.anon_id}, {dur_str}. "
                f"Walang appointment. Paki-check po."
            ),
            details={
                "anon_id": session.anon_id,
                "zone": zone,
                "duration_sec": round(duration_sec, 1),
            },
            cooldown_key=f"loiter_{session.anon_id}_{zone}",
        )

    def fire_vehicle_mismatch(
        self, vsession: VehicleSession, exit_occupancy: int
    ) -> Optional[AlertRecord]:
        diff = vsession.entry_occupancy - exit_occupancy
        entry_t = datetime.fromtimestamp(vsession.entry_time).strftime("%I:%M %p")
        return self.fire(
            severity=AlertSeverity.MEDIUM,
            alert_type="vehicle_occupancy_mismatch",
            message=(
                f"Vehicle mismatch – {vsession.anon_id}: "
                f"entry={vsession.entry_occupancy}, exit={exit_occupancy}. "
                f"{diff} person(s) unaccounted."
            ),
            taglish_sms=(
                f"ALERT: {vsession.anon_id} – {vsession.entry_occupancy} persons "
                f"pumasok ({entry_t}), {exit_occupancy} lumabas. "
                f"May {diff} tao pa nasa loob. Imbestigahan po."
            ),
            details={
                "anon_id": vsession.anon_id,
                "entry_occupancy": vsession.entry_occupancy,
                "exit_occupancy": exit_occupancy,
                "unaccounted": diff,
            },
            cooldown_key=f"vehicle_mismatch_{vsession.anon_id}",
        )

    def fire_missing_bag(
        self, session: PersonSession, last_zone: Optional[str]
    ) -> Optional[AlertRecord]:
        last_seen = last_zone or "unknown zone"
        return self.fire(
            severity=AlertSeverity.LOW,
            alert_type="missing_bag",
            message=(
                f"Missing bag – {session.anon_id}: "
                f"entered with {session.entry_bag}, exited without bag. "
                f"Last seen: {last_seen}."
            ),
            taglish_sms=(
                f"ALERT: {session.anon_id} – pumasok na may {session.entry_bag}, "
                f"lumabas na walang bag. "
                f"Huling nakita sa {last_seen}. Check lost and found po."
            ),
            details={
                "anon_id": session.anon_id,
                "entry_bag": session.entry_bag,
                "exit_bag": session.exit_bag,
                "last_zone": last_seen,
            },
            cooldown_key=f"missing_bag_{session.anon_id}",
        )

    def fire_after_hours(
        self, session: PersonSession, zone: str
    ) -> Optional[AlertRecord]:
        return self.fire(
            severity=AlertSeverity.HIGH,
            alert_type="after_hours_presence",
            message=f"After-hours: {session.anon_id} still in {zone}.",
            taglish_sms=(
                f"ALERT: {session.anon_id} nasa {zone} "
                f"pagkatapos ng gate close. Paki-check po."
            ),
            details={"anon_id": session.anon_id, "zone": zone},
            cooldown_key=f"after_hours_{session.anon_id}",
        )

    def get_by_severity(self, severity: AlertSeverity) -> List[AlertRecord]:
        return [a for a in self.active_alerts if a.severity == severity and not a.acknowledged]


# ── Drawing and display helpers ───────────────────────────────────────────────


def _color_for_class(name: str) -> Tuple[int, int, int]:
    v = abs(hash(name)) % 255
    return (int((v * 3) % 255), int((v * 7) % 255), int((v * 11) % 255))


def draw_zones(frame: np.ndarray, zones: List[ZoneDefinition]) -> np.ndarray:
    """Draws named zone boxes onto the frame."""
    out = frame.copy()
    h, w = frame.shape[:2]
    for zone in zones:
        x1, y1 = int(w * zone.ratio_box[0]), int(h * zone.ratio_box[1])
        x2, y2 = int(w * zone.ratio_box[2]), int(h * zone.ratio_box[3])
        thickness = 3 if zone.restricted else 2
        cv2.rectangle(out, (x1, y1), (x2, y2), zone.color_bgr, thickness)
        label = f"[R] {zone.name}" if zone.restricted else zone.name
        cv2.putText(out, label, (x1 + 4, y1 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, zone.color_bgr, 1)
    return out


def draw_entry_line(frame: np.ndarray, line_y: int) -> np.ndarray:
    out = frame.copy()
    cv2.line(out, (0, line_y), (out.shape[1], line_y), (0, 255, 255), 2)
    cv2.putText(out, "ENTRY / EXIT LINE", (10, line_y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    return out


def draw_detections(
    frame: np.ndarray,
    detections: List[Dict],
    active_sessions: Dict[int, PersonSession],
) -> np.ndarray:
    """Draws bounding boxes; uses anonymized Person_XXX IDs on person boxes."""
    out = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        class_name = det["class"]
        track_id = det.get("track_id")
        color = _color_for_class(class_name)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        if class_name == PERSON_CLASS and track_id is not None:
            session = active_sessions.get(track_id)
            label = session.anon_id if session else f"T{track_id}"
        else:
            conf = det.get("conf")
            label = f"{class_name} {conf:.2f}" if conf else class_name
        cv2.putText(out, label, (x1, max(10, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
    return out


def _draw_text_wrapped(
    panel: np.ndarray,
    text: str,
    x: int,
    y: int,
    max_w: int,
    font_scale: float,
    color: Tuple[int, int, int],
    thickness: int = 1,
    line_height: int = 16,
) -> int:
    """Draw text that wraps to fit within max_w pixels. Returns new y position."""
    words = text.split()
    line = ""
    for word in words:
        test = (line + " " + word).strip()
        (tw, _), _ = cv2.getTextSize(test, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        if tw > max_w and line:
            cv2.putText(panel, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, color, thickness, cv2.LINE_AA)
            y += line_height
            line = word
        else:
            line = test
    if line:
        cv2.putText(panel, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, thickness, cv2.LINE_AA)
        y += line_height
    return y


def _stat_pair(
    panel: np.ndarray,
    left_label: str, left_val: str, left_col: Tuple[int, int, int],
    right_label: str, right_val: str, right_col: Tuple[int, int, int],
    x_left: int, x_right: int, y: int,
) -> None:
    """Draw one two-column stat row: label above value, two columns."""
    lbl_col = (110, 110, 130)
    cv2.putText(panel, left_label,  (x_left,  y),      cv2.FONT_HERSHEY_SIMPLEX, 0.30, lbl_col, 1, cv2.LINE_AA)
    cv2.putText(panel, left_val,    (x_left,  y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.58, left_col,  1, cv2.LINE_AA)
    cv2.putText(panel, right_label, (x_right, y),      cv2.FONT_HERSHEY_SIMPLEX, 0.30, lbl_col, 1, cv2.LINE_AA)
    cv2.putText(panel, right_val,   (x_right, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.58, right_col, 1, cv2.LINE_AA)


def _build_right_panel(
    height: int,
    panel_w: int,
    daily: DailyCounter,
    session_mgr: SessionManager,
    alert_mgr: AlertManager,
    counters: CounterState,
    gate_closed: bool,
    current_people: int = 0,
    current_bags: int = 0,
    frame_index: int = 0,
) -> np.ndarray:
    """Build the dark right-side info & alert panel as a standalone image."""
    panel = np.full((height, panel_w, 3), (18, 18, 24), dtype=np.uint8)
    pad = 12
    inner_w = panel_w - pad * 2
    half = inner_w // 2
    x_left = pad
    x_right = pad + half
    y = 0

    # ── Header bar ───────────────────────────────────────────────────────────
    cv2.rectangle(panel, (0, 0), (panel_w, 56), (30, 30, 42), -1)
    cv2.putText(panel, "SENTRY-SCHOOL", (pad, 24),
                cv2.FONT_HERSHEY_DUPLEX, 0.72, (255, 255, 255), 1, cv2.LINE_AA)
    ts_now = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(panel, ts_now, (pad, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (140, 140, 160), 1, cv2.LINE_AA)
    frame_txt = f"#{frame_index}"
    (fw, _), _ = cv2.getTextSize(frame_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.30, 1)
    cv2.putText(panel, frame_txt, (panel_w - fw - pad, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (70, 130, 70), 1, cv2.LINE_AA)
    y = 62

    # Gate status pill
    gate_color = (0, 50, 180) if gate_closed else (0, 120, 50)
    gate_label = "  GATE CLOSED  " if gate_closed else "  GATE OPEN  "
    cv2.rectangle(panel, (pad, y), (pad + 118, y + 18), gate_color, -1)
    cv2.putText(panel, gate_label, (pad + 4, y + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (255, 255, 255), 1, cv2.LINE_AA)
    # Live in-frame badge (right side of gate pill)
    badge_x = pad + 126
    cv2.rectangle(panel, (badge_x, y), (panel_w - pad, y + 18), (40, 40, 55), -1)
    cv2.putText(panel, f"Live: {current_people}p  {current_bags}b",
                (badge_x + 4, y + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (120, 220, 120), 1, cv2.LINE_AA)
    y += 26

    # ── Counters section ──────────────────────────────────────────────────────
    cv2.line(panel, (pad, y), (panel_w - pad, y), (55, 55, 70), 1)
    y += 8
    cv2.putText(panel, "COUNTERS", (pad, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (130, 200, 255), 1, cv2.LINE_AA)
    y += 16

    inside = session_mgr.get_still_inside()
    row_h = 28  # label(10) + value(18) = 28 per row, no gap needed

    _stat_pair(panel,
               "Entries", str(daily.entries), (100, 220, 100),
               "Exits",   str(daily.exits),   (100, 180, 255),
               x_left, x_right, y)
    y += row_h + 4
    cv2.line(panel, (pad + 2, y), (panel_w - pad - 2, y), (38, 38, 50), 1)
    y += 4

    _stat_pair(panel,
               "People In",  str(counters.people_in),  (160, 230, 160),
               "People Out", str(counters.people_out), (160, 200, 255),
               x_left, x_right, y)
    y += row_h + 4
    cv2.line(panel, (pad + 2, y), (panel_w - pad - 2, y), (38, 38, 50), 1)
    y += 4

    _stat_pair(panel,
               "Bags In",  str(counters.bags_in),  (210, 200, 140),
               "Bags Out", str(counters.bags_out), (210, 180, 120),
               x_left, x_right, y)
    y += row_h + 4
    cv2.line(panel, (pad + 2, y), (panel_w - pad - 2, y), (38, 38, 50), 1)
    y += 4

    _stat_pair(panel,
               "Cars In",  str(counters.vehicles_in),  (200, 160, 220),
               "Cars Out", str(counters.vehicles_out), (180, 140, 210),
               x_left, x_right, y)
    y += row_h + 4
    cv2.line(panel, (pad + 2, y), (panel_w - pad - 2, y), (38, 38, 50), 1)
    y += 4

    # Inside Now — full width, larger
    cv2.putText(panel, "Inside Now", (pad, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (110, 110, 130), 1, cv2.LINE_AA)
    cv2.putText(panel, str(inside), (pad, y + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 220, 80), 2, cv2.LINE_AA)
    y += 36

    # ── Active alerts section ─────────────────────────────────────────────────
    y += 4
    cv2.line(panel, (pad, y), (panel_w - pad, y), (55, 55, 70), 1)
    y += 8
    all_alerts = (
        alert_mgr.get_by_severity(AlertSeverity.HIGH) +
        alert_mgr.get_by_severity(AlertSeverity.MEDIUM) +
        alert_mgr.get_by_severity(AlertSeverity.LOW)
    )
    header_col = (255, 100, 100) if all_alerts else (100, 220, 100)
    cv2.putText(panel, f"ACTIVE ALERTS  ({len(all_alerts)})", (pad, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, header_col, 1, cv2.LINE_AA)
    y += 18

    card_h = 68  # height per alert card (message + sms + timestamp)
    char_w = 6   # approx pixels per char at 0.28 font scale
    max_chars = (inner_w - 14) // char_w

    if not all_alerts:
        cv2.putText(panel, "No active alerts. Campus is clear.", (pad, y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (100, 200, 100), 1, cv2.LINE_AA)
        y += 20
    else:
        for alert in all_alerts:
            if y + card_h > height - 28:
                remaining = len(all_alerts) - all_alerts.index(alert)
                cv2.putText(panel, f"  +{remaining} more alert(s)…", (pad, y + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.28, (160, 100, 100), 1, cv2.LINE_AA)
                break
            color = SEVERITY_COLOR_BGR[alert.severity]
            cv2.rectangle(panel, (pad, y), (panel_w - pad, y + card_h), (28, 28, 40), -1)
            cv2.rectangle(panel, (pad, y), (pad + 4, y + card_h), color, -1)
            # Severity + type
            type_label = alert.alert_type.replace("_", " ").title()
            cv2.putText(panel, f"{alert.severity.value}  {type_label}",
                        (pad + 8, y + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv2.LINE_AA)
            # Message line
            msg = alert.message[:max_chars] + ("…" if len(alert.message) > max_chars else "")
            cv2.putText(panel, msg, (pad + 8, y + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.27, (195, 195, 195), 1, cv2.LINE_AA)
            # SMS/Taglish line
            sms = alert.taglish_sms[:max_chars] + ("…" if len(alert.taglish_sms) > max_chars else "")
            cv2.putText(panel, sms, (pad + 8, y + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.27, (120, 180, 120), 1, cv2.LINE_AA)
            # Second SMS line if needed
            if len(alert.taglish_sms) > max_chars:
                sms2 = alert.taglish_sms[max_chars:max_chars * 2] + ("…" if len(alert.taglish_sms) > max_chars * 2 else "")
                cv2.putText(panel, sms2, (pad + 8, y + 53),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.27, (120, 180, 120), 1, cv2.LINE_AA)
            ts_alert = datetime.fromtimestamp(alert.timestamp).strftime("%H:%M:%S")
            cv2.putText(panel, ts_alert, (pad + 8, y + card_h - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.25, (80, 80, 100), 1, cv2.LINE_AA)
            y += card_h + 3

    # ── Legend / footer ───────────────────────────────────────────────────────
    cv2.rectangle(panel, (0, height - 24), (panel_w, height), (30, 30, 42), -1)
    cv2.putText(panel, "[R]=Restricted   Q=quit",
                (pad, height - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (90, 90, 110), 1, cv2.LINE_AA)

    return panel


def _build_log_strip(
    total_w: int,
    log_buf: "Deque[Tuple[str, Tuple[int,int,int]]]",
    strip_h: int = 120,
) -> np.ndarray:
    """Render the most recent log entries as a strip below the main frame."""
    strip = np.full((strip_h, total_w, 3), (14, 14, 20), dtype=np.uint8)
    cv2.line(strip, (0, 0), (total_w, 0), (55, 55, 70), 1)
    cv2.putText(strip, "EVENT LOG", (12, 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (130, 200, 255), 1, cv2.LINE_AA)

    line_h = 16
    max_lines = (strip_h - 20) // line_h
    visible = list(log_buf)[-max_lines:]
    for i, (msg, col) in enumerate(visible):
        y = 24 + i * line_h
        # Truncate to fit strip width
        max_chars = (total_w - 24) // 7
        display = msg[:max_chars] + ("…" if len(msg) > max_chars else "")
        cv2.putText(strip, display, (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, col, 1, cv2.LINE_AA)
    return strip


def build_display_frame(
    camera_frame: np.ndarray,
    daily: DailyCounter,
    session_mgr: SessionManager,
    alert_mgr: AlertManager,
    counters: CounterState,
    gate_closed: bool,
    current_people: int = 0,
    current_bags: int = 0,
    panel_w: int = 340,
    log_buf: Optional["Deque[Tuple[str, Tuple[int,int,int]]]"] = None,
    frame_index: int = 0,
) -> np.ndarray:
    """Compose the final display: camera left, info panel right, log strip below."""
    h = camera_frame.shape[0]
    sep_v = np.full((h, 3, 3), (55, 55, 70), dtype=np.uint8)
    right = _build_right_panel(
        h, panel_w, daily, session_mgr, alert_mgr, counters,
        gate_closed, current_people, current_bags, frame_index,
    )
    top = np.hstack([camera_frame, sep_v, right])

    if log_buf is not None:
        total_w = top.shape[1]
        sep_h = np.full((2, total_w, 3), (55, 55, 70), dtype=np.uint8)
        log_strip = _build_log_strip(total_w, log_buf)
        return np.vstack([top, sep_h, log_strip])
    return top


# ── Utility helpers ───────────────────────────────────────────────────────────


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


def append_jsonl(path: str, payload: Dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload) + "\n")


def write_json(path: str, payload: Dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def class_name_for(names, cls_id: int) -> str:
    if isinstance(names, dict):
        return names.get(cls_id, str(cls_id))
    if isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
        return names[cls_id]
    return str(cls_id)


def side_of_line(center_y: float, line_y: int) -> str:
    return "top" if center_y < line_y else "bottom"


def crossing_direction(prev: str, curr: str, direction_in: str) -> Optional[str]:
    if prev == curr:
        return None
    if direction_in == "top_to_bottom":
        return "in" if (prev == "top" and curr == "bottom") else "out"
    return "in" if (prev == "bottom" and curr == "top") else "out"


def find_person_bag(person_det: Dict, all_detections: List[Dict]) -> Optional[str]:
    """Find a bag associated with a person.

    Strategy 1: bag center falls inside the person's bounding box.
    Strategy 2: nearest bag within 120 px of the person's center.
    Returns the bag class name, or None if no bag is found.
    """
    px1, py1, px2, py2 = person_det["bbox"]
    for det in all_detections:
        if det["class"] not in BAG_CLASSES:
            continue
        cx, cy = det["center"]
        if px1 <= cx <= px2 and py1 <= cy <= py2:
            return det["class"]
    # Proximity fallback
    pcx, pcy = person_det["center"]
    best_dist, best_class = 120.0, None
    for det in all_detections:
        if det["class"] not in BAG_CLASSES:
            continue
        cx, cy = det["center"]
        dist = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
        if dist < best_dist:
            best_dist, best_class = dist, det["class"]
    return best_class


def in_bbox(center: Tuple[float, float], bbox: List[float]) -> bool:
    x, y = center
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def zone_at(
    center: Tuple[float, float],
    zones: List[ZoneDefinition],
    frame_shape: Tuple,
) -> Optional[ZoneDefinition]:
    """Return the first zone whose pixel box contains the given center."""
    h, w = frame_shape[:2]
    for zone in zones:
        x1 = int(w * zone.ratio_box[0])
        y1 = int(h * zone.ratio_box[1])
        x2 = int(w * zone.ratio_box[2])
        y2 = int(h * zone.ratio_box[3])
        if x1 <= center[0] <= x2 and y1 <= center[1] <= y2:
            return zone
    return None


# ── VLM Q&A engine ────────────────────────────────────────────────────────────


class SentryVlmEngine:
    """Rules-based Q&A engine that reads the structured state snapshot.

    Answers security-relevant questions in English and Taglish.
    No heavy AI model is needed – the intelligence lives in the YOLO
    detections + session logic above.
    """

    def answer(self, question: str, state: Dict) -> str:
        q = question.lower().strip()
        sessions = state.get("active_sessions", [])
        alerts = state.get("active_alerts", [])
        vehicles = state.get("vehicles", [])
        daily = state.get("daily", {})
        counts = state.get("counts", {})

        if any(w in q for w in ("still inside", "how many people", "sino nasa loob")):
            n = len(sessions)
            return f"{n} person(s) currently inside campus."

        if any(w in q for w in ("alert", "danger", "issue", "problema")):
            if not alerts:
                return "No active alerts. Campus status is normal. Wala pang problema."
            high = sum(1 for a in alerts if a.get("severity") == "HIGH")
            med = sum(1 for a in alerts if a.get("severity") == "MEDIUM")
            low = sum(1 for a in alerts if a.get("severity") == "LOW")
            parts = [f"{n} {s}" for n, s in [(high, "HIGH"), (med, "MEDIUM"), (low, "LOW")] if n]
            return f"Active alerts: {', '.join(parts)}. Total: {len(alerts)}."

        if any(w in q for w in ("loiter", "restricted", "restricted zone")):
            loiter = [a for a in alerts if a.get("type") == "loitering"]
            if not loiter:
                return "No loitering detected in any restricted zone."
            return f"{len(loiter)} loitering alert(s). Latest: {loiter[-1].get('message', '')}"

        if "bag" in q and any(w in q for w in ("missing", "wala", "mismatch")):
            bag_alerts = [a for a in alerts if a.get("type") == "missing_bag"]
            if not bag_alerts:
                return "No missing bag alerts. Lahat ng bags ay presente."
            return f"{len(bag_alerts)} missing bag alert(s). {bag_alerts[-1].get('message', '')}"

        if "vehicle" in q and any(w in q for w in ("occupancy", "mismatch", "people", "tao")):
            v_alerts = [a for a in alerts if a.get("type") == "vehicle_occupancy_mismatch"]
            if not v_alerts:
                return f"No vehicle mismatch. {len(vehicles)} vehicle(s) currently tracked."
            return v_alerts[-1].get("message", "Vehicle mismatch detected.")

        if any(w in q for w in ("summary", "today", "daily", "report")):
            return (
                f"Today ({daily.get('date', 'N/A')}): "
                f"{daily.get('entries', 0)} entries, "
                f"{daily.get('exits', 0)} exits. "
                f"{len(sessions)} currently inside."
            )

        if any(w in q for w in ("sms", "taglish", "mensahe", "text")):
            if not alerts:
                return "Walang active alerts ngayon. Campus ay maayos."
            latest = alerts[-1]
            return latest.get("taglish_sms", "Walang mensahe.")

        if any(w in q for w in ("bags in", "bags out", "bag count")):
            delta = counts.get("bags_in", 0) - counts.get("bags_out", 0)
            return (
                f"Bags in: {counts.get('bags_in', 0)}, "
                f"out: {counts.get('bags_out', 0)}, "
                f"delta: {delta}."
            )

        return (
            "Pwede kang magtanong tungkol sa: alerts, loitering, missing bag, "
            "vehicle occupancy, daily summary, bags in/out, SMS. "
            "Example: 'Any active alerts?' / 'Is there loitering?' / "
            "'How many people still inside?'"
        )

    def caption_frame(self, _frame: np.ndarray, state: Dict) -> str:
        n_sessions = len(state.get("active_sessions", []))
        n_alerts = len(state.get("active_alerts", []))
        daily = state.get("daily", {})
        return (
            f"Sentry-School: {n_sessions} person(s) inside. "
            f"Entries today: {daily.get('entries', 0)}. "
            f"Active alerts: {n_alerts}."
        )


# ── Default zone layout (Sentry-School architecture) ─────────────────────────
# These map to the camera zones in Figure 2 of the document.
# In a single-camera simulation the frame is divided into named regions.
# Adjust the ratio_box values to match your specific camera angle.

DEFAULT_ZONES: List[ZoneDefinition] = [
    ZoneDefinition(
        name="Hallway",
        ratio_box=(0.0, 0.57, 1.0, 0.80),
        restricted=False,
        loiter_threshold_sec=300,
        color_bgr=(0, 200, 80),
    ),
    ZoneDefinition(
        name="Faculty Office",
        ratio_box=(0.0, 0.25, 0.40, 0.57),
        restricted=True,
        loiter_threshold_sec=480,  # 8-minute threshold per document example
        color_bgr=(60, 60, 220),
    ),
    ZoneDefinition(
        name="Principal's Office",
        ratio_box=(0.60, 0.10, 1.00, 0.42),
        restricted=True,
        loiter_threshold_sec=300,
        color_bgr=(0, 80, 200),
    ),
    ZoneDefinition(
        name="Storage Room",
        ratio_box=(0.40, 0.10, 0.60, 0.38),
        restricted=True,
        loiter_threshold_sec=60,  # strictest – should never be unattended long
        color_bgr=(0, 120, 240),
    ),
]


# ── Pipeline config dataclass ─────────────────────────────────────────────────


@dataclass
class SentryConfig:
    source: str
    camera_backend: str
    model_path: str
    conf: float
    iou: float
    line_y_ratio: float
    direction_in: str
    save_dir: str
    snapshot_interval_sec: float
    max_frames: int
    show: bool
    window_scale: float
    vlm_interactive: bool
    qa_log_path: str
    gate_close_hour: int
    gate_close_minute: int
    action_cooldown_sec: int
    demo: bool  # lower thresholds for quick alert testing


# ── Main pipeline loop ────────────────────────────────────────────────────────


def run_pipeline(config: SentryConfig) -> None:
    if not ULTRALYTICS_AVAILABLE:
        raise RuntimeError(f"ultralytics required. Error: {YOLO_IMPORT_ERROR}")

    ensure_dir(config.save_dir)
    events_path = os.path.join(config.save_dir, "sentry_events.jsonl")
    alerts_path = os.path.join(config.save_dir, "sentry_alerts.jsonl")
    state_path = os.path.join(config.save_dir, "sentry_state.json")
    frame_path = os.path.join(config.save_dir, "frame_latest.jpg")

    model = YOLO(config.model_path)
    names = model.names

    cap = open_capture(config.source, config.camera_backend)
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open video source. On Windows try --camera-backend dshow."
        )

    # Demo mode: lower loiter thresholds so alerts fire in seconds, not minutes
    active_zones = DEFAULT_ZONES
    if config.demo:
        active_zones = [
            ZoneDefinition(
                name=z.name,
                ratio_box=z.ratio_box,
                restricted=z.restricted,
                loiter_threshold_sec=10,
                color_bgr=z.color_bgr,
            )
            for z in DEFAULT_ZONES
        ]

    session_mgr = SessionManager(events_path)
    cooldown = 5 if config.demo else config.action_cooldown_sec
    alert_mgr = AlertManager(alerts_path, cooldown_sec=cooldown)
    vlm_engine = SentryVlmEngine()
    counters = CounterState()
    daily = DailyCounter()
    track_states: Dict[int, TrackState] = {}
    vehicle_occupancy_prev: Dict[int, int] = {}

    # Rolling log buffer displayed in the GUI log strip
    LOG_COLORS = {
        "entry":   (100, 230, 100),
        "exit":    (100, 180, 255),
        "vehicle": (200, 160, 220),
        "alert":   (255, 120, 80),
        "sms":     (120, 200, 120),
        "vlm":     (200, 200, 100),
        "info":    (160, 160, 160),
    }
    log_buf: Deque[Tuple[str, Tuple[int, int, int]]] = collections.deque(maxlen=60)

    def _log(msg: str, kind: str = "info") -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line)
        log_buf.append((line, LOG_COLORS.get(kind, LOG_COLORS["info"])))

    question_queue: queue.Queue = queue.Queue()
    stop_event = threading.Event()

    if config.vlm_interactive:
        def _question_worker() -> None:
            while not stop_event.is_set():
                try:
                    raw = input("Question (or 'quit'): ").strip()
                except EOFError:
                    break
                if raw.lower() in {"quit", "exit"}:
                    stop_event.set()
                    break
                if raw:
                    question_queue.put(raw)
        threading.Thread(target=_question_worker, daemon=True).start()

    zones = active_zones
    last_snapshot = 0.0
    last_status_ts = 0.0   # drives the 2-second heartbeat log
    frame_index = 0
    window_initialized = False

    while True:
        if stop_event.is_set():
            break

        ret, frame = cap.read()
        if not ret:
            # Windows fallback: try DirectShow backend once
            if os.name == "nt" and config.camera_backend != "dshow":
                cap.release()
                cap = open_capture(config.source, "dshow")
                ret, frame = cap.read()
                if not ret:
                    break
            else:
                break

        frame_index += 1
        now = time.time()
        daily.tick()
        height, width = frame.shape[:2]

        if config.show and not window_initialized:
            cv2.namedWindow("Sentry-School", cv2.WINDOW_NORMAL)
            scale = max(0.5, min(config.window_scale, 4.0))
            panel_w = 340
            log_strip_h = 122  # 120px strip + 2px separator
            cv2.resizeWindow("Sentry-School",
                             int((width + panel_w + 3) * scale),
                             int((height + log_strip_h) * scale))
            window_initialized = True

        line_y = int(height * config.line_y_ratio)

        # ── YOLO tracking (ByteTrack) ─────────────────────────────────────────
        results = model.track(
            frame,
            persist=True,
            conf=config.conf,
            iou=config.iou,
            tracker="bytetrack.yaml",
            verbose=False,
        )

        detections: List[Dict] = []
        boxes = results[0].boxes if results else None
        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls.item())
                class_name = class_name_for(names, cls_id)
                conf_val = float(box.conf.item()) if box.conf is not None else None
                xyxy = box.xyxy[0].tolist()
                cx = (xyxy[0] + xyxy[2]) / 2
                cy = (xyxy[1] + xyxy[3]) / 2
                track_id = int(box.id.item()) if box.id is not None else None
                detections.append({
                    "class": class_name,
                    "bbox": xyxy,
                    "center": (cx, cy),
                    "track_id": track_id,
                    "conf": conf_val,
                })

        person_centers = [d["center"] for d in detections if d["class"] == PERSON_CLASS]
        current_people = len(person_centers)
        current_bags = len([d for d in detections if d["class"] in BAG_CLASSES])
        vehicles_this_frame: List[Dict] = []

        # ── Per-detection processing ──────────────────────────────────────────
        for det in detections:
            class_name = det["class"]
            center = det["center"]
            track_id = det["track_id"]
            if track_id is None:
                continue

            ts = track_states.setdefault(track_id, TrackState())
            ts.last_seen = now
            side = side_of_line(center[1], line_y)

            # ── Line-crossing events ──────────────────────────────────────────
            if ts.last_side is not None:
                direction = crossing_direction(ts.last_side, side, config.direction_in)

                if class_name == PERSON_CLASS and direction == "in":
                    counters.people_in += 1
                    daily.entries += 1
                    bag = find_person_bag(det, detections)
                    session = session_mgr.open_person_session(track_id, bag)
                    append_jsonl(events_path, {
                        "timestamp": now,
                        "type": "person_entry",
                        "anon_id": session.anon_id,
                        "entry_bag": bag,
                    })
                    _log(f"[ENTRY] {session.anon_id} entered"
                         + (f" with {bag}" if bag else " (no bag)"), "entry")

                elif class_name == PERSON_CLASS and direction == "out":
                    counters.people_out += 1
                    daily.exits += 1
                    bag = find_person_bag(det, detections)
                    session = session_mgr.close_person_session(track_id, bag)
                    if session:
                        _log(f"[EXIT] {session.anon_id} exited"
                             + (f" with {bag}" if bag else " (no bag)"), "exit")
                        if session.entry_bag is not None and session.exit_bag is None:
                            last_z = (session.zone_visits[-1].zone_name
                                      if session.zone_visits else None)
                            al = alert_mgr.fire_missing_bag(session, last_z)
                            if al:
                                _log(f"[ALERT-LOW] {al.message}", "alert")
                                _log(f"[SMS] {al.taglish_sms}", "sms")
                    append_jsonl(events_path, {
                        "timestamp": now,
                        "type": "person_exit",
                        "track_id": track_id,
                        "exit_bag": bag,
                    })

                elif class_name in BAG_CLASSES and direction == "in":
                    counters.bags_in += 1
                elif class_name in BAG_CLASSES and direction == "out":
                    counters.bags_out += 1

                elif class_name in VEHICLE_CLASSES and direction == "in":
                    counters.vehicles_in += 1
                    occupancy = sum(1 for pc in person_centers if in_bbox(pc, det["bbox"]))
                    vsession = session_mgr.open_vehicle_session(track_id, occupancy)
                    _log(f"[CAR-IN] {vsession.anon_id} entered, occupancy={occupancy}", "vehicle")

                elif class_name in VEHICLE_CLASSES and direction == "out":
                    counters.vehicles_out += 1
                    occupancy = sum(1 for pc in person_centers if in_bbox(pc, det["bbox"]))
                    vsession = session_mgr.vehicle_sessions.get(track_id)
                    if vsession and vsession.entry_occupancy > occupancy:
                        al = alert_mgr.fire_vehicle_mismatch(vsession, occupancy)
                        if al:
                            _log(f"[ALERT-MED] {al.message}", "alert")
                            _log(f"[SMS] {al.taglish_sms}", "sms")
                    append_jsonl(events_path, {
                        "timestamp": now,
                        "type": "vehicle_exit",
                        "anon_id": vsession.anon_id if vsession else "?",
                        "exit_occupancy": occupancy,
                    })

            ts.last_side = side

            # ── Zone tracking + loitering (persons only) ──────────────────────
            if class_name == PERSON_CLASS:
                current_zone_def = zone_at(center, zones, frame.shape)
                current_zone_name = current_zone_def.name if current_zone_def else None
                session = session_mgr.active_sessions.get(track_id)

                if session:
                    # Log zone transitions the moment they happen
                    old_zone = session.current_zone
                    session_mgr.update_zone(track_id, current_zone_name, now)
                    if old_zone != session.current_zone:
                        new_z = session.current_zone or "out of zone"
                        _log(f"[ZONE] {session.anon_id} → {new_z}", "info")

                    # Loitering check: person in a restricted zone too long?
                    if (current_zone_def and current_zone_def.restricted
                            and session.current_zone_entry is not None):
                        dwell = now - session.current_zone_entry
                        if (dwell >= current_zone_def.loiter_threshold_sec
                                and not session.loitering_alerted.get(current_zone_name)):
                            al = alert_mgr.fire_loitering(session, current_zone_name, dwell)
                            if al:
                                session.loitering_alerted[current_zone_name] = True
                                _log(f"[ALERT-HIGH] {al.message}", "alert")
                                _log(f"[SMS] {al.taglish_sms}", "sms")

            # ── Vehicle occupancy tracking (in-frame) ─────────────────────────
            if class_name in VEHICLE_CLASSES:
                occupancy = sum(1 for pc in person_centers if in_bbox(pc, det["bbox"]))
                vsession = session_mgr.vehicle_sessions.get(track_id)
                anon_id = vsession.anon_id if vsession else f"Vehicle_T{track_id}"
                vehicles_this_frame.append({
                    "track_id": track_id,
                    "anon_id": anon_id,
                    "occupancy": occupancy,
                    "bbox": det["bbox"],
                    "center": center,
                })
                prev_occ = vehicle_occupancy_prev.get(track_id)
                if prev_occ is not None and prev_occ != occupancy:
                    append_jsonl(events_path, {
                        "timestamp": now,
                        "type": "vehicle_occupancy_change",
                        "anon_id": anon_id,
                        "from": prev_occ,
                        "to": occupancy,
                    })
                vehicle_occupancy_prev[track_id] = occupancy

        # ── Periodic status heartbeat (keeps log strip alive between events) ──
        if now - last_status_ts >= 2.0:
            last_status_ts = now
            ts_str = datetime.now().strftime("%H:%M:%S")
            n_veh = len(vehicles_this_frame)
            log_buf.append((
                f"[{ts_str}] Frame {frame_index}  |  "
                f"{current_people} person(s)  {current_bags} bag(s)  "
                f"{n_veh} vehicle(s) in view",
                LOG_COLORS["info"],
            ))
            for s in session_mgr.active_sessions.values():
                zone_str = s.current_zone or "no zone"
                dwell = int(now - s.current_zone_entry) if s.current_zone_entry else 0
                log_buf.append((
                    f"[{ts_str}]   {s.anon_id}  in {zone_str}  ({dwell}s dwell)",
                    LOG_COLORS["info"],
                ))

        # ── After-hours presence check ────────────────────────────────────────
        gate_closed = (
            (datetime.now().hour, datetime.now().minute)
            >= (config.gate_close_hour, config.gate_close_minute)
        )
        if gate_closed:
            for session in list(session_mgr.active_sessions.values()):
                if session.current_zone and session.current_zone_entry:
                    dwell = now - session.current_zone_entry
                    if dwell >= 60:
                        al = alert_mgr.fire_after_hours(session, session.current_zone)
                        if al:
                            _log(f"[ALERT-HIGH] {al.message}", "alert")
                            _log(f"[SMS] {al.taglish_sms}", "sms")

        # ── Stale track cleanup ───────────────────────────────────────────────
        stale = [tid for tid, ts in track_states.items() if now - ts.last_seen > 3.0]
        for tid in stale:
            track_states.pop(tid, None)

        # ── DPA data lifecycle ────────────────────────────────────────────────
        session_mgr.mark_confidential_expired()

        # ── State snapshot ────────────────────────────────────────────────────
        active_alert_dicts = [
            {
                "severity": a.severity.value,
                "type": a.alert_type,
                "message": a.message,
                "taglish_sms": a.taglish_sms,
                "timestamp": a.timestamp,
                "details": a.details,
            }
            for a in (
                alert_mgr.get_by_severity(AlertSeverity.HIGH)
                + alert_mgr.get_by_severity(AlertSeverity.MEDIUM)
                + alert_mgr.get_by_severity(AlertSeverity.LOW)
            )
        ]
        state_payload: Dict = {
            "timestamp": now,
            "frame_size": {"width": width, "height": height},
            "counts": {
                "people_in": counters.people_in,
                "people_out": counters.people_out,
                "bags_in": counters.bags_in,
                "bags_out": counters.bags_out,
            },
            "current": {"people": current_people, "bags": current_bags},
            "daily": {
                "entries": daily.entries,
                "exits": daily.exits,
                "date": daily.date,
                "still_inside": session_mgr.get_still_inside(),
            },
            "active_sessions": [
                {
                    "anon_id": s.anon_id,
                    "entry_bag": s.entry_bag,
                    "current_zone": s.current_zone,
                    "entry_time": s.entry_time,
                }
                for s in session_mgr.active_sessions.values()
            ],
            "vehicles": vehicles_this_frame,
            "active_alerts": active_alert_dicts,
            "gate_closed": gate_closed,
        }
        write_json(state_path, state_payload)

        # ── Periodic frame snapshot ───────────────────────────────────────────
        if now - last_snapshot >= config.snapshot_interval_sec:
            cv2.imwrite(frame_path, frame)
            last_snapshot = now

        # ── VLM Q&A ───────────────────────────────────────────────────────────
        try:
            question = question_queue.get_nowait()
        except queue.Empty:
            question = None
        if question:
            answer = vlm_engine.answer(question, state_payload)
            _log(f"[VLM] Q: {question}", "vlm")
            _log(f"[VLM] A: {answer}", "vlm")
            append_jsonl(config.qa_log_path, {
                "timestamp": now,
                "question": question,
                "answer": answer,
            })

        # ── Live display ──────────────────────────────────────────────────────
        if config.show:
            vis = draw_zones(frame, zones)
            vis = draw_entry_line(vis, line_y)
            vis = draw_detections(vis, detections, session_mgr.active_sessions)
            vis = build_display_frame(
                vis, daily, session_mgr, alert_mgr, counters,
                gate_closed, current_people, current_bags,
                log_buf=log_buf,
                frame_index=frame_index,
            )
            cv2.imshow("Sentry-School", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if config.max_frames and frame_index >= config.max_frames:
            break

    cap.release()
    if config.show:
        cv2.destroyAllWindows()
    print(f"\n[DONE] Processed {frame_index} frames.")
    print(f"       State   → {state_path}")
    print(f"       Events  → {events_path}")
    print(f"       Alerts  → {alerts_path}")


# ── CLI argument parsing ──────────────────────────────────────────────────────


def parse_args() -> SentryConfig:
    p = argparse.ArgumentParser(
        description="Sentry-School: AI-Powered Public Safety Pipeline"
    )
    p.add_argument("--source", default="0",
                   help="Camera index (0 = default webcam) or path to video file")
    p.add_argument("--camera-backend", default="auto",
                   choices=["auto", "dshow", "msmf", "any"],
                   help="OpenCV capture backend (dshow recommended on Windows)")
    p.add_argument("--model", default="yolov8n.pt",
                   help="YOLOv8 weights file (auto-downloaded on first run)")
    p.add_argument("--conf", type=float, default=0.25,
                   help="Detection confidence threshold")
    p.add_argument("--iou", type=float, default=0.45,
                   help="NMS IOU threshold")
    p.add_argument("--line-y", type=float, default=0.55,
                   help="Entry/exit line position as a fraction of frame height (0–1)")
    p.add_argument("--direction-in", default="top_to_bottom",
                   choices=["top_to_bottom", "bottom_to_top"],
                   help="Which direction across the line counts as 'entering'")
    p.add_argument("--save-dir", default="artifacts",
                   help="Folder where JSON state, events, and snapshots are written")
    p.add_argument("--snapshot-interval", type=float, default=1.0,
                   help="How often (seconds) to save a JPEG frame snapshot")
    p.add_argument("--max-frames", type=int, default=0,
                   help="Stop after this many frames (0 = run until 'q' is pressed)")
    p.add_argument("--show", action="store_true",
                   help="Open a live OpenCV window with the HUD overlay")
    p.add_argument("--window-scale", type=float, default=1.5,
                   help="Scale factor for the display window")
    p.add_argument("--vlm-interactive", action="store_true",
                   help="Enable interactive Q and A in the terminal while running")
    p.add_argument("--qa-log", default="artifacts/sentry_qa.jsonl",
                   help="File path for Q and A log")
    p.add_argument("--gate-close-hour", type=int, default=18,
                   help="Hour (24h) when the gate is considered closed")
    p.add_argument("--gate-close-minute", type=int, default=0)
    p.add_argument("--action-cooldown", type=int, default=60,
                   help="Minimum seconds between repeat alerts of the same type")
    p.add_argument("--demo", action="store_true",
                   help="Demo mode: lowers loiter thresholds to 10s and cooldown to 5s "
                        "so alerts fire immediately for testing")
    args = p.parse_args()

    return SentryConfig(
        source=args.source,
        camera_backend=args.camera_backend,
        model_path=args.model,
        conf=args.conf,
        iou=args.iou,
        line_y_ratio=args.line_y,
        direction_in=args.direction_in,
        save_dir=args.save_dir,
        snapshot_interval_sec=args.snapshot_interval,
        max_frames=args.max_frames,
        show=args.show,
        window_scale=args.window_scale,
        vlm_interactive=args.vlm_interactive,
        qa_log_path=args.qa_log,
        gate_close_hour=args.gate_close_hour,
        gate_close_minute=args.gate_close_minute,
        action_cooldown_sec=args.action_cooldown,
        demo=args.demo,
    )


if __name__ == "__main__":
    run_pipeline(parse_args())
