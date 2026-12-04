
import cv2
import mediapipe as mp
import urllib.request
import os

class HandDetector:
    def __init__(self, max_hands=2, detection_confidence=0.6):

        self.max_hands = max_hands

        self.model_path = "models/hand_landmarker.task"

        os.makedirs("models", exist_ok=True)

        if not os.path.exists(self.model_path):
            print("Downloading hand detection model...")

            url = (
                "https://storage.googleapis.com/"
                "mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/1/"
                "hand_landmarker.task"
            )

            urllib.request.urlretrieve(url, self.model_path)

        BaseOptions = mp.tasks.BaseOptions

        HandLandmarker = mp.tasks.vision.HandLandmarker

        HandLandmarkerOptions = (
            mp.tasks.vision.HandLandmarkerOptions
        )

        VisionRunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=self.model_path
            ),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence
        )

        self.detector = HandLandmarker.create_from_options(options)

    def detect(self, frame, timestamp_ms):

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        results = self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        return results

    def close(self):
        self.detector.close()
