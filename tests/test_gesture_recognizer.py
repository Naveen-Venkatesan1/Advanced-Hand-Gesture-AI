from intelligence.gesture_recognizer import GestureRecognizer


def test_static_gestures():
    recognizer = GestureRecognizer()

    test_cases = [
        ([0, 0, 0, 0, 0], "FIST"),
        ([1, 1, 1, 1, 1], "OPEN_PALM"),
        ([0, 1, 0, 0, 0], "POINTING"),
        ([0, 1, 1, 0, 0], "PEACE"),
        ([0, 1, 1, 1, 0], "THREE"),
        ([0, 1, 1, 1, 1], "FOUR"),
        ([1, 0, 0, 0, 0], "THUMBS_UP"),
    ]

    for fingers, expected in test_cases:
        result = recognizer.recognize(fingers)

        assert result["gesture"] == expected, (
            f"Expected {expected}, got {result['gesture']}"
        )

        print(f"PASS: {expected}")


def test_confidence():
    recognizer = GestureRecognizer()

    result = None

    for _ in range(7):
        result = recognizer.recognize([1, 1, 1, 1, 1])

    assert result["stable_gesture"] == "OPEN_PALM"
    assert result["confidence"] == 100.0

    print("PASS: Gesture confidence and stability")


def test_unknown_gesture():
    recognizer = GestureRecognizer()

    result = recognizer.recognize([1, 0, 1, 0, 1])

    assert result["gesture"] == "UNKNOWN"

    print("PASS: Unknown gesture detection")


def test_invalid_input():
    recognizer = GestureRecognizer()

    try:
        recognizer.recognize([1, 0, 1])
    except ValueError:
        print("PASS: Invalid input validation")
        return

    raise AssertionError("Invalid input was not rejected")


def test_reset():
    recognizer = GestureRecognizer()

    recognizer.recognize([1, 1, 1, 1, 1])
    recognizer.reset()

    assert len(recognizer.history) == 0
    assert recognizer.previous_position is None

    print("PASS: Gesture engine reset")


if __name__ == "__main__":
    print("\n=== GESTURE RECOGNIZER TESTS ===\n")

    test_static_gestures()
    test_confidence()
    test_unknown_gesture()
    test_invalid_input()
    test_reset()

    print("\nALL GESTURE TESTS PASSED")