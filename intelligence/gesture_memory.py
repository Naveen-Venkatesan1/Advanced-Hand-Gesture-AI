
"""
Advanced Gesture Memory Engine
Stores, learns, and adapts to user gesture patterns.
"""

import json
import os
import time
import threading

from collections import defaultdict
from pathlib import Path


class GestureMemory:

    def __init__(self, memory_file="data/gesture_memory.json",
                 max_history=1000):

        self.memory_file = Path(memory_file)
        self.max_history = max_history

        self.lock = threading.RLock()

        self.memory = {
            "gesture_profiles": {},
            "gesture_history": [],
            "statistics": {
                "total_recognitions": 0,
                "total_learning_events": 0
            }
        }

        self.memory_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.load_memory()

    def load_memory(self):

        with self.lock:

            if not self.memory_file.exists():
                self.save_memory()
                return

            try:

                with open(
                    self.memory_file,
                    "r",
                    encoding="utf-8"
                ) as file:

                    loaded = json.load(file)

                if isinstance(loaded, dict):
                    self.memory.update(loaded)

            except (json.JSONDecodeError, OSError):
                print("Warning: Memory file unavailable. Starting fresh.")

    def save_memory(self):

        with self.lock:

            temporary_file = self.memory_file.with_suffix(".tmp")

            with open(
                temporary_file,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    self.memory,
                    file,
                    indent=4
                )

            os.replace(
                temporary_file,
                self.memory_file
            )

    def remember_gesture(self, gesture_name, confidence=1.0):

        if not isinstance(gesture_name, str) or not gesture_name.strip():
            raise ValueError("Invalid gesture name")

        if not isinstance(confidence, (int, float)):
            raise ValueError("Confidence must be numeric")

        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Confidence must be between 0 and 1")

        gesture_name = gesture_name.strip().upper()

        with self.lock:

            profiles = self.memory["gesture_profiles"]

            if gesture_name not in profiles:

                profiles[gesture_name] = {
                    "recognition_count": 0,
                    "average_confidence": 0.0,
                    "first_seen": time.time(),
                    "last_seen": None
                }

            profile = profiles[gesture_name]

            old_count = profile["recognition_count"]

            profile["recognition_count"] += 1

            profile["average_confidence"] = (
                profile["average_confidence"] * old_count
                + confidence
            ) / profile["recognition_count"]

            profile["last_seen"] = time.time()

            self.memory["gesture_history"].append({
                "gesture": gesture_name,
                "confidence": confidence,
                "timestamp": time.time()
            })

            self.memory["gesture_history"] = (
                self.memory["gesture_history"][-self.max_history:]
            )

            self.memory["statistics"]["total_recognitions"] += 1
            self.memory["statistics"]["total_learning_events"] += 1

            self.save_memory()

            return profile.copy()

    def get_gesture_profile(self, gesture_name):

        with self.lock:

            return self.memory["gesture_profiles"].get(
                gesture_name.strip().upper()
            )

    def get_history(self, limit=20):

        if limit < 0:
            raise ValueError("Limit cannot be negative")

        with self.lock:

            return self.memory["gesture_history"][-limit:] if limit else []

    def get_statistics(self):

        with self.lock:

            return {
                **self.memory["statistics"],
                "unique_gestures": len(
                    self.memory["gesture_profiles"]
                ),
                "stored_history": len(
                    self.memory["gesture_history"]
                )
            }

    def forget_gesture(self, gesture_name):

        gesture_name = gesture_name.strip().upper()

        with self.lock:

            removed = self.memory["gesture_profiles"].pop(
                gesture_name,
                None
            )

            self.memory["gesture_history"] = [
                item for item in self.memory["gesture_history"]
                if item["gesture"] != gesture_name
            ]

            self.save_memory()

            return removed is not None

    def reset(self):

        with self.lock:

            self.memory = {
                "gesture_profiles": {},
                "gesture_history": [],
                "statistics": {
                    "total_recognitions": 0,
                    "total_learning_events": 0
                }
            }

            self.save_memory()
