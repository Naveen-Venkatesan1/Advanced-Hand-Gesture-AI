
import cv2
import time

from vision.hand_detector import HandDetector
from intelligence.finger_counter import FingerCounter


def main():

    print("Starting Advanced Hand Gesture AI...")
    
    detector = HandDetector(max_hands=2)
    counter = FingerCounter()

    webcam = cv2.VideoCapture(0)

    if not webcam.isOpened():
        print("ERROR: Webcam not connected!")
        detector.close()
        return

    print("Webcam connected successfully!")
    print("Live finger counting started!")
    print("Press Q to quit.")

    start_time = time.monotonic()
    previous_timestamp = 0

    try:
        while True:

            success, frame = webcam.read()

            if not success:
                print("Failed to capture frame.")
                break

            frame = cv2.flip(frame, 1)

            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )

            timestamp_ms = max(
                timestamp_ms,
                previous_timestamp + 1
            )
            previous_timestamp = timestamp_ms

            results = detector.detect(frame, timestamp_ms)

            if results.hand_landmarks:

                for index, hand_landmarks in enumerate(
                    results.hand_landmarks
                ):

                    handedness = "Right"

                    if index < len(results.handedness):
                        handedness = (
                            results.handedness[index][0].category_name
                        )

                    # Convert normalized landmarks to pixels
                    height, width, _ = frame.shape

                    points = []

                    for landmark in hand_landmarks:
                        x = int(landmark.x * width)
                        y = int(landmark.y * height)
                        points.append((x, y))

                    # Count fingers
                    result = counter.count_fingers(
                        hand_landmarks,
                        handedness
                    )

                    count = result["count"]

                    # Draw landmarks
                    for x, y in points:
                        cv2.circle(
                            frame,
                            (x, y),
                            5,
                            (0, 255, 255),
                            -1
                        )

                    # Display information
                    cv2.putText(
                        frame,
                        f"Hand {index + 1}: {handedness}",
                        (20, 50 + index * 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 0, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Fingers: {count}",
                        (20, 85 + index * 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Raised: {', '.join(result['raised_fingers'])}",
                        (20, 120 + index * 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 255),
                        2
                    )

            cv2.imshow("Advanced AI Finger Counting", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        webcam.release()
        detector.close()
        cv2.destroyAllWindows()

        print("Finger counting stopped successfully!")


if __name__ == "__main__":
    main()
