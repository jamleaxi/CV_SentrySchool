# -*- coding: utf-8 -*-
"""Vision Language Model (VLM) Demo - Guard Q and A on top of LVM state.

This script answers questions using structured LVM output. It can run in
mock mode (no heavy model) or optional local LLaVA if installed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class VlmConfig:
    state_path: str = "artifacts/lvm_state.json"
    frame_path: str = "artifacts/frame_latest.jpg"
    backend: str = "mock"
    model_id: str = ""


def load_state(path: str) -> Dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def summarize_state(state: Dict) -> str:
    counts = state.get("counts", {})
    current = state.get("current", {})
    loiter = state.get("loitering", {}).get("active", [])
    vehicles = state.get("vehicles", [])
    return (
        f"People in/out: {counts.get('people_in', 0)}/{counts.get('people_out', 0)}. "
        f"Bags in/out: {counts.get('bags_in', 0)}/{counts.get('bags_out', 0)}. "
        f"Current people: {current.get('people', 0)}. "
        f"Loitering: {len(loiter)}. "
        f"Vehicles tracked: {len(vehicles)}."
    )


class MockVlmEngine:
    def answer(self, question: str, state: Dict) -> str:
        q = question.lower().strip()
        counts = state.get("counts", {})
        loiter = state.get("loitering", {}).get("active", [])
        vehicles = state.get("vehicles", [])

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


class LlavaEngine:
    def __init__(self, model_id: str):
        from transformers import AutoProcessor, LlavaForConditionalGeneration
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = LlavaForConditionalGeneration.from_pretrained(model_id).to(self.device)

    def answer(self, question: str, state: Dict, image_path: Optional[str]) -> str:
        from PIL import Image

        prompt = (
            "You are a school CCTV assistant. Use the JSON state and image to answer. "
            f"State JSON: {json.dumps(state)}\nQuestion: {question}\nAnswer:"
        )
        image = Image.open(image_path).convert("RGB") if image_path and os.path.exists(image_path) else None
        if image is None:
            inputs = self.processor(text=prompt, return_tensors="pt").to(self.device)
        else:
            inputs = self.processor(text=prompt, images=image, return_tensors="pt").to(self.device)
        output = self.model.generate(**inputs, max_new_tokens=128)
        return self.processor.decode(output[0], skip_special_tokens=True)


def build_engine(config: VlmConfig):
    if config.backend == "llava":
        if not config.model_id:
            raise RuntimeError("Set --model-id for the LLaVA backend.")
        return LlavaEngine(config.model_id)
    return MockVlmEngine()


def parse_args() -> VlmConfig:
    parser = argparse.ArgumentParser(description="School CCTV VLM Q and A")
    parser.add_argument("--state", default="artifacts/lvm_state.json", help="LVM state JSON path")
    parser.add_argument("--frame", default="artifacts/frame_latest.jpg", help="Latest frame image path")
    parser.add_argument("--backend", default="mock", choices=["mock", "llava"], help="VLM backend")
    parser.add_argument("--model-id", default="", help="Local LLaVA model id or path")
    parser.add_argument("--question", default="", help="Question to ask")
    parser.add_argument("--loop", action="store_true", help="Ask multiple questions")
    args = parser.parse_args()

    return VlmConfig(
        state_path=args.state,
        frame_path=args.frame,
        backend=args.backend,
        model_id=args.model_id,
    )


def main() -> None:
    config = parse_args()
    state = load_state(config.state_path)
    engine = build_engine(config)

    print(summarize_state(state))

    if config.backend == "llava":
        def ask(question: str) -> str:
            return engine.answer(question, state, config.frame_path)
    else:
        def ask(question: str) -> str:
            return engine.answer(question, state)

    if config.question:
        print(ask(config.question))
        return

    if not config.loop:
        print("Provide --question or use --loop to ask interactively.")
        return

    while True:
        question = input("Question (or 'quit'): ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        print(ask(question))


if __name__ == "__main__":
    main()

