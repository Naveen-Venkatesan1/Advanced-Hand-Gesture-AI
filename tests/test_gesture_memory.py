
from intelligence.gesture_memory import GestureMemory


def main():

    print("\n=== GESTURE MEMORY TESTS ===\n")

    memory = GestureMemory(
        memory_file="data/test_gesture_memory.json"
    )

    memory.reset()

    # Test 1: Remember gesture
    memory.remember_gesture("FIST", 0.95)
    print("PASS: Gesture memory storage")

    # Test 2: Multiple observations
    memory.remember_gesture("FIST", 0.85)
    profile = memory.get_gesture_profile("FIST")

    assert profile["recognition_count"] == 2
    print("PASS: Gesture recognition history")

    # Test 3: Average confidence
    assert abs(profile["average_confidence"] - 0.90) < 0.001
    print("PASS: Confidence learning")

    # Test 4: Different gestures
    memory.remember_gesture("PEACE", 0.98)

    assert memory.get_gesture_profile("PEACE") is not None
    print("PASS: Multiple gesture profiles")

    # Test 5: History
    history = memory.get_history()

    assert len(history) == 3
    print("PASS: Gesture history tracking")

    # Test 6: Statistics
    stats = memory.get_statistics()

    assert stats["total_recognitions"] == 3
    assert stats["unique_gestures"] == 2

    print("PASS: Memory analytics")

    # Test 7: Persistent storage
    restored = GestureMemory(
        memory_file="data/test_gesture_memory.json"
    )

    assert restored.get_gesture_profile("FIST") is not None
    print("PASS: Persistent memory")

    # Test 8: Forget gesture
    assert memory.forget_gesture("PEACE") is True
    assert memory.get_gesture_profile("PEACE") is None

    print("PASS: Gesture forgetting")

    # Test 9: Invalid confidence
    try:
        memory.remember_gesture("INVALID", 1.5)
        raise AssertionError("Invalid confidence accepted")
    except ValueError:
        print("PASS: Input validation")

    # Cleanup
    memory.reset()

    print("\nALL GESTURE MEMORY TESTS PASSED!")


if __name__ == "__main__":
    main()
