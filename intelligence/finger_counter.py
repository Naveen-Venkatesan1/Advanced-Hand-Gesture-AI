class FingerCounter:

    def count_fingers(self, hand_landmarks):

        fingers = []

        # Index finger
        fingers.append(
            hand_landmarks[8].y < hand_landmarks[6].y
        )

        # Middle finger
        fingers.append(
            hand_landmarks[12].y < hand_landmarks[10].y
        )

        # Ring finger
        fingers.append(
            hand_landmarks[16].y < hand_landmarks[14].y
        )

        # Pinky finger
        fingers.append(
            hand_landmarks[20].y < hand_landmarks[18].y
        )

        return sum(fingers), fingers