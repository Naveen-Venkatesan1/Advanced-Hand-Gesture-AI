
"""
Advanced Adaptive Gesture Learning Engine
Learns user-specific gesture patterns and adapts recognition confidence.
"""

import json
import math
import os
import threading
import time

from pathlib import Path
from collections import defaultdict


class AdaptiveGestureLearning:

    def __init__(
        self,
        storage_path="data/adaptive_learning.json",
        learning_rate=0.15,
        max_samples=500
    ):
        if not 0 < learning_rate <= 1:
            raise ValueError("Learning rate must be between 0 and 1")

        if max_samples < 1:
            raise ValueError("max_samples must be positive")

        self.storage_path = Path(storage_path)
        self.learning_rate = learning_rate
        self.max_samples = max_samples
        self.lock = threading.RLock()

        self.data = {
            "profiles": {},
            "statistics": {
                "total_samples": 0,
                "successful_samples": 0,
                "rejected_samples": 0
            }
        }

        self.storage_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.load()

    def load(self):
        with self.lock:
            if not self.storage_path.exists():
                self.save()
                return

            try:
                with self.storage_path.open(
                    "r", encoding="utf-8"
                ) as file:
                    loaded = json.load(file)

                if not isinstance(loaded, dict):
                    raise ValueError("Invalid learning data")

                self.data["profiles"] = loaded.get(
                    "profiles", {}
                )

                self.data["statistics"].update(
                    loaded.get("statistics", {})
                )

            except (OSError, ValueError, TypeError):
                print("Warning: Starting with fresh learning data.")

    def save(self):
        with self.lock:
            temporary = self.storage_path.with_suffix(".tmp")

            with temporary.open(
                "w", encoding="utf-8"
            ) as file:
                json.dump(
                    self.data,
                    file,
                    indent=4
                )

            os.replace(temporary, self.storage_path)

    def _validate(self, gesture, confidence):
        if not isinstance(gesture, str) or not gesture.strip():
            raise ValueError("Gesture must be a non-empty string")

        if isinstance(confidence, bool) or not isinstance(
            confidence, (int, float)
        ):
            raise ValueError("Confidence must be numeric")

        if not math.isfinite(confidence):
            raise ValueError("Confidence must be finite")

        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")

    def learn(self, gesture, confidence, successful=True):
        self._validate(gesture, confidence)

        if not isinstance(successful, bool):
            raise ValueError("successful must be boolean")

        gesture = gesture.strip().upper()

        with self.lock:
            profiles = self.data["profiles"]

            if gesture not in profiles:
                profiles[gesture] = {
                    "samples": [],
                    "average_confidence": 0.0,
                    "adaptive_threshold": 0.55,
                    "success_rate": 0.0,
                    "total_samples": 0,
                    "last_updated": None
                }

            profile = profiles[gesture]

            profile["samples"].append({
                "confidence": float(confidence),
                "successful": successful,
                "timestamp": time.time()
            })

            profile["samples"] = (
                profile["samples"][-self.max_samples:]
            )

            old_average = profile["average_confidence"]

            profile["total_samples"] += 1

            profile["average_confidence"] = (
                old_average * (1 - self.learning_rate)
                + confidence * self.learning_rate
            )

            if successful:
                self.data["statistics"]["successful_samples"] += 1
            else:
                self.data["statistics"]["rejected_samples"] += 1

            self.data["statistics"]["total_samples"] += 1

            samples = profile["samples"]

            profile["success_rate"] = (
                sum(item["successful"] for item in samples)
                / len(samples)
            )

            target_threshold = max(
                0.35,
                min(
                    0.90,
                    profile["average_confidence"] * 0.75
                )
            )

            profile["adaptive_threshold"] = (
                profile["adaptive_threshold"]
                * (1 - self.learning_rate)
                + target_threshold * self.learning_rate
            )

            profile["last_updated"] = time.time()

            self.save()

            return self.get_profile(gesture)

    def get_profile(self, gesture):
        if not isinstance(gesture, str):
            raise ValueError("Gesture must be a string")

        with self.lock:
            profile = self.data["profiles"].get(
                gesture.strip().upper()
            )

            if profile is None:
                return None

            return {
                key: value
                for key, value in profile.items()
                if key != "samples"
            }

    def should_accept(self, gesture, confidence):
        self._validate(gesture, confidence)

        with self.lock:
            profile = self.data["profiles"].get(
                gesture.strip().upper()
            )

            threshold = (
                profile["adaptive_threshold"]
                if profile
                else 0.55
            )

            return confidence >= threshold

    def get_statistics(self):
        with self.lock:
            return {
                **self.data["statistics"],
                "unique_gestures": len(
                    self.data["profiles"]
                )
            }

    def reset(self):
        with self.lock:
            self.data = {
                "profiles": {},
                "statistics": {
                    "total_samples": 0,
                    "successful_samples": 0,
                    "rejected_samples": 0
                }
            }

            self.save()
