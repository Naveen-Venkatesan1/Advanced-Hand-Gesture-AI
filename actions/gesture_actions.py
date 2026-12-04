
"""
Advanced Gesture Action Engine
Maps recognized hand gestures to laptop actions.
"""

import time
import threading
import logging

try:
    import pyautogui
    PYAUTOGUI_AVAILABLE = True
except ImportError:
    PYAUTOGUI_AVAILABLE = False


class GestureActionEngine:

    def __init__(self, cooldown=0.8):

        self.cooldown = cooldown
        self.last_action_time = {}
        self.lock = threading.RLock()
        self.enabled = True

        self.action_map = {
            "OPEN_PALM": self.pause_action,
            "FIST": self.play_action,
            "THUMBS_UP": self.volume_up,
            "THUMBS_DOWN": self.volume_down,
            "PEACE": self.next_action,
            "POINTING": self.previous_action,
            "THREE": self.take_screenshot,
        }

        logging.basicConfig(level=logging.INFO)

    def execute(self, gesture_name):

        if not self.enabled:
            return False

        if not isinstance(gesture_name, str):
            return False

        gesture_name = gesture_name.strip().upper()

        with self.lock:

            current_time = time.monotonic()

            last_time = self.last_action_time.get(
                gesture_name, 0
            )

            if current_time - last_time < self.cooldown:
                return False

            action = self.action_map.get(gesture_name)

            if action is None:
                return False

            try:
                action()
                self.last_action_time[gesture_name] = current_time

                logging.info(
                    "Gesture executed: %s",
                    gesture_name
                )

                return True

            except Exception:
                logging.exception("Gesture action failed")
                return False

    @staticmethod
    def pause_action():
        if PYAUTOGUI_AVAILABLE:
            pyautogui.press("playpause")

    @staticmethod
    def play_action():
        if PYAUTOGUI_AVAILABLE:
            pyautogui.press("playpause")

    @staticmethod
    def volume_up():
        if PYAUTOGUI_AVAILABLE:
            pyautogui.press("volumeup")

    @staticmethod
    def volume_down():
        if PYAUTOGUI_AVAILABLE:
            pyautogui.press("volumedown")

    @staticmethod
    def next_action():
        if PYAUTOGUI_AVAILABLE:
            pyautogui.press("nexttrack")

    @staticmethod
    def previous_action():
        if PYAUTOGUI_AVAILABLE:
            pyautogui.press("prevtrack")

    @staticmethod
    def take_screenshot():
        if PYAUTOGUI_AVAILABLE:
            screenshot = pyautogui.screenshot()
            screenshot.save(
                f"screenshot_{int(time.time())}.png"
            )

    def enable(self):
        self.enabled = True

    def disable(self):
        self.enabled = False

    def reset(self):
        with self.lock:
            self.last_action_time.clear()
