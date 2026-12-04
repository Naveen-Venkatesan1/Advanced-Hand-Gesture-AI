
import cv2
import time
from vision.hand_detector import HandDetector


def main():
    print("Starting Advanced Hand Detection Test...")

    detector = HandDetector(max_hands=2)

    webcam = cv2.VideoCapture(0)

    if not webcam.isOpened():
        print("ERROR: Cannot connect to webcam!")
        detector.close()
        return

    print("Webcam connected successfully!")
    print("Hand detection is running...")
    print("Press Q to quit.")

    start_time = time.monotonic()

    try:
        while True:
            success, frame = webcam.read()

            if not success:
                print("Failed to read webcam frame.")
                break

            frame = cv2.flip(frame, 1)

            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )

            results = detector.detect(frame, timestamp_ms)

            hand_count = len(results.hand_landmarks)

            cv2.putText(
                frame,
                f"Hands Detected: {hand_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            for hand_index, hand_landmarks in enumerate(
                results.hand_landmarks
            ):

                for landmark in hand_landmarks:
                    height, width, _ = frame.shape

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 255, 255),
                        -1
                    )

                wrist = hand_landmarks[0]

                wrist_x = int(wrist.x * frame.shape[1])
                wrist_y = int(wrist.y * frame.shape[0])

                cv2.putText(
                    frame,
                    f"Hand {hand_index + 1}",
                    (wrist_x, wrist_y - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 0, 0),
                    2
                )

            cv2.imshow(
                "Advanced AI Hand Detection",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        webcam.release()
        cv2.destroyAllWindows()
        detector.close()

        print("Hand detection stopped successfully!")


if __name__ == "__main__":
    main()
