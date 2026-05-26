# -*- coding: utf-8 -*-
"""Vision Language Action (VLA) Demo - rules engine for school CCTV.

No AI is required here. Actions are simple if/then rules based on LVM output.
Actions are logged to artifacts/vla_actions.jsonl for a dashboard.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional


@dataclass
class VlaConfig:
    state_path: str = "artifacts/lvm_state.json"
    actions_path: str = "artifacts/vla_actions.jsonl"
    prev_state_path: str = "artifacts/vla_prev_state.json"
    gate_close_hour: int = 18
    gate_close_minute: int = 0
    loiter_after_close_sec: int = 60
    bag_mismatch_threshold: int = 1
    campus_zone_ratio: tuple = (0.2, 0.2, 0.8, 0.8)


def load_json(path: str) -> Dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: str, payload: Dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def append_action(path: str, action_type: str, details: Dict) -> None:
    event = {"timestamp": datetime.now(timezone.utc).isoformat(), "action": action_type, "details": details}
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")


def in_zone(center: List[float], frame_size: Dict, zone_ratio: tuple) -> bool:
    width = frame_size.get("width", 1)
    height = frame_size.get("height", 1)
    x1 = width * zone_ratio[0]
    y1 = height * zone_ratio[1]
    x2 = width * zone_ratio[2]
    y2 = height * zone_ratio[3]
    return x1 <= center[0] <= x2 and y1 <= center[1] <= y2


class ActionDispatcher:
    def __init__(self, actions_path: str):
        self.actions_path = actions_path

    def send_sms(self, message: str) -> None:
        append_action(self.actions_path, "send_sms", {"message": message})

    def lock_turnstile(self) -> None:
        append_action(self.actions_path, "lock_turnstile", {})

    def close_exit_barrier(self) -> None:
        append_action(self.actions_path, "close_exit_barrier", {})

    def trigger_strobe(self) -> None:
        append_action(self.actions_path, "trigger_strobe", {})

    def play_pa(self, message: str) -> None:
        append_action(self.actions_path, "public_address", {"message": message})

    def record_clip(self, reason: str) -> None:
        append_action(self.actions_path, "record_clip", {"reason": reason})

    def notify_guard(self, message: str) -> None:
        append_action(self.actions_path, "notify_guard", {"message": message})


def evaluate_rules(state: Dict, prev_state: Dict, dispatcher: ActionDispatcher, config: VlaConfig) -> None:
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


def parse_args() -> VlaConfig:
    parser = argparse.ArgumentParser(description="School CCTV VLA rules engine")
    parser.add_argument("--state", default="artifacts/lvm_state.json", help="LVM state JSON path")
    parser.add_argument("--actions", default="artifacts/vla_actions.jsonl", help="Actions log path")
    parser.add_argument("--prev-state", default="artifacts/vla_prev_state.json", help="Previous state path")
    parser.add_argument("--gate-close-hour", type=int, default=18, help="Gate close hour (0-23)")
    parser.add_argument("--gate-close-minute", type=int, default=0, help="Gate close minute")
    parser.add_argument("--loiter-after-close", type=int, default=60, help="Loiter seconds after close")
    parser.add_argument("--bag-mismatch", type=int, default=1, help="Bag mismatch threshold")
    args = parser.parse_args()

    return VlaConfig(
        state_path=args.state,
        actions_path=args.actions,
        prev_state_path=args.prev_state,
        gate_close_hour=args.gate_close_hour,
        gate_close_minute=args.gate_close_minute,
        loiter_after_close_sec=args.loiter_after_close,
        bag_mismatch_threshold=args.bag_mismatch,
    )


def main() -> None:
    config = parse_args()
    state = load_json(config.state_path)
    if not state:
        print("No LVM state found. Run the LVM script first.")
        return
    prev_state = load_json(config.prev_state_path)
    dispatcher = ActionDispatcher(config.actions_path)
    evaluate_rules(state, prev_state, dispatcher, config)
    save_json(config.prev_state_path, state)


if __name__ == "__main__":
    main()