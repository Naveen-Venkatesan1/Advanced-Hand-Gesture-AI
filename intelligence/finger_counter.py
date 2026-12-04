
class FingerCounter:

    def __init__(self):
        self.finger_names = [
            "Thumb",
            "Index",
            "Middle",
            "Ring",
            "Pinky"
        ]

    def count_fingers(self, hand_landmarks, handedness="Right"):

        fingers = []

        # Thumb detection based on hand orientation
        thumb_tip = hand_landmarks[4]
        thumb_ip = hand_landmarks[3]

        if handedness.lower() == "right":
            thumb_raised = thumb_tip.x > thumb_ip.x
        else:
            thumb_raised = thumb_tip.x < thumb_ip.x

        fingers.append(thumb_raised)

        # Index finger
        index_raised = (
            hand_landmarks[8].y < hand_landmarks[6].y
        )
        fingers.append(index_raised)

        # Middle finger
        middle_raised = (
            hand_landmarks[12].y < hand_landmarks[10].y
        )
        fingers.append(middle_raised)

        # Ring finger
        ring_raised = (
            hand_landmarks[16].y < hand_landmarks[14].y
        )
        fingers.append(ring_raised)

        # Pinky finger
        pinky_raised = (
            hand_landmarks[20].y < hand_landmarks[18].y
        )
        fingers.append(pinky_raised)

        # Calculate total
        finger_count = sum(fingers)

        # Identify raised fingers
        raised_fingers = [
            name
            for name, raised in zip(self.finger_names, fingers)
            if raised
        ]

        return {
            "count": finger_count,
            "fingers": fingers,
            "raised_fingers": raised_fingers
        }
