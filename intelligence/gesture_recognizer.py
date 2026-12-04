
import time
from collections import deque, Counter


class GestureRecognizer:
    """
    Advanced temporal hand gesture recognition engine.
    Uses finger states, motion history and confidence scoring.
    """

    GESTURES = {
        (0, 0, 0, 0, 0): "FIST",
        (1, 1, 1, 1, 1): "OPEN_PALM",
        (0, 1, 0, 0, 0): "POINTING",
        (0, 1, 1, 0, 0): "PEACE",
        (0, 1, 1, 1, 0): "THREE",
        (0, 1, 1, 1, 1): "FOUR",
        (1, 0, 0, 0, 1): "CALL_ME",
        (1, 1, 0, 0, 1): "ROCK",
        (0, 1, 0, 0, 1): "SPIDERMAN",
        (1, 0, 0, 0, 0): "THUMBS_UP",
    }

    def __init__(self, history_size=7):
        self.history = deque(maxlen=history_size)
        self.previous_position = None
        self.previous_time = None

    def recognize(self, finger_states, wrist=None):
        if len(finger_states) != 5:
            raise ValueError("Exactly 5 finger states are required.")

        states = tuple(int(bool(value)) for value in finger_states)

        gesture = self.GESTURES.get(states, "UNKNOWN")

        self.history.append(gesture)

        counts = Counter(self.history)
        stable_gesture, frequency = counts.most_common(1)[0]

        confidence = frequency / len(self.history)

        motion = self._calculate_motion(wrist)

        return {
            "gesture": gesture,
            "stable_gesture": stable_gesture,
            "confidence": round(confidence * 100, 2),
            "motion": motion,
            "timestamp": time.time()
        }

    def _calculate_motion(self, wrist):
        if wrist is None:
            return "UNKNOWN"

        current_time = time.monotonic()

        if self.previous_position is None:
            self.previous_position = wrist
            self.previous_time = current_time
            return "STATIONARY"

        dx = wrist[0] - self.previous_position[0]
        dy = wrist[1] - self.previous_position[1]

        elapsed = max(current_time - self.previous_time, 0.001)

        speed = ((dx ** 2 + dy ** 2) ** 0.5) / elapsed

        self.previous_position = wrist
        self.previous_time = current_time

        if speed < 0.05:
            return "STATIONARY"

        if abs(dx) > abs(dy):
            return "RIGHT" if dx > 0 else "LEFT"

        return "DOWN" if dy > 0 else "UP"

    def reset(self):
        self.history.clear()
        self.previous_position = None
        self.previous_time = None
