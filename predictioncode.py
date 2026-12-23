import cv2
import mediapipe as mp
import numpy as np
import joblib
import pandas as pd

# ============================================================
# SETTINGS
# ============================================================

MODEL_FILE = "gesture_model.joblib"

# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("Loading model...")

model_data = joblib.load(MODEL_FILE)

model = model_data["model"]
label_encoder = model_data["label_encoder"]

print("Model loaded successfully!")

print("Classes:")
print(label_encoder.classes_)

# ============================================================
# MEDIAPIPE
# ============================================================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ============================================================
# FEATURE EXTRACTION
# IMPORTANT:
# This must match the feature extraction used during training.
# ============================================================

def extract_landmarks(hand_landmarks):

    coordinates = []

    # --------------------------------------------------------
    # Wrist is landmark 0
    # --------------------------------------------------------

    wrist = hand_landmarks.landmark[0]

    # --------------------------------------------------------
    # Make coordinates relative to wrist
    # --------------------------------------------------------

    for landmark in hand_landmarks.landmark:

        x = landmark.x - wrist.x
        y = landmark.y - wrist.y
        z = landmark.z - wrist.z

        coordinates.append([
            x,
            y,
            z
        ])

    # --------------------------------------------------------
    # Calculate hand scale
    # --------------------------------------------------------

    max_distance = 0

    for x, y, z in coordinates:

        distance = np.sqrt(
            x * x +
            y * y +
            z * z
        )

        if distance > max_distance:
            max_distance = distance

    if max_distance == 0:
        max_distance = 1

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    features = []

    for x, y, z in coordinates:

        features.extend([
            x / max_distance,
            y / max_distance,
            z / max_distance
        ])

    return features


# ============================================================
# KANNADA LABEL DISPLAY
# ============================================================





# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Could not open camera.")

    exit()


print()
print("============================================")
print("Kannada Gesture Recognition")
print("============================================")
print("Press Q to quit.")
print("Show one hand to the camera.")
print("============================================")
print()


# ============================================================
# REAL-TIME LOOP
# ============================================================

while True:

    success, frame = cap.read()

    if not success:

        print("Could not read camera frame.")
        break

    # Mirror image
    frame = cv2.flip(
        frame,
        1
    )

    # --------------------------------------------------------
    # Convert BGR → RGB
    # --------------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------------------------
    # MediaPipe
    # --------------------------------------------------------

    results = hands.process(
        rgb_frame
    )

    prediction = "No hand"
    confidence_text = ""

    # --------------------------------------------------------
    # Hand detected
    # --------------------------------------------------------

    if results.multi_hand_landmarks:

        hand_landmarks = (
            results.multi_hand_landmarks[0]
        )

        # ----------------------------------------------------
        # Draw landmarks
        # ----------------------------------------------------

        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        # ----------------------------------------------------
        # Extract 63 features
        # ----------------------------------------------------

        features = extract_landmarks(
            hand_landmarks
        )

        # Convert to NumPy array
        features = np.array(
            features,
            dtype=np.float32
        ).reshape(
            1,
            -1
        )

        # Use the same column names as training (avoids sklearn warning)
        feature_names = getattr(model, "feature_names_in_", None)
        if feature_names is not None:
            features = pd.DataFrame(features, columns=feature_names)

        # ----------------------------------------------------
        # Predict
        # ----------------------------------------------------

        prediction_number = model.predict(
            features
        )

        # Convert number → English label
        predicted_label = (
            label_encoder.inverse_transform(
                prediction_number
            )[0]
        )

        prediction = predicted_label

        # ----------------------------------------------------
        # Confidence
        # ----------------------------------------------------

        try:

            probabilities = model.predict_proba(
                features
            )[0]

            best_index = np.argmax(
                probabilities
            )

            confidence = (
                probabilities[best_index] * 100
            )

            confidence_text = (
                f"Confidence: {confidence:.1f}%"
            )

        except:

            confidence_text = ""

        

        # ----------------------------------------------------
        # Display
        # ----------------------------------------------------

        cv2.putText(
            frame,
            f"Prediction: {prediction}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 255, 0),
            3
        )

        

        cv2.putText(
            frame,
            confidence_text,
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

    else:

        cv2.putText(
            frame,
            "Show your hand",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    # --------------------------------------------------------
    # Display camera
    # --------------------------------------------------------

    cv2.imshow(
        "Kannada Gesture Recognition",
        frame
    )

    # --------------------------------------------------------
    # Quit
    # --------------------------------------------------------

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

hands.close()

print("Camera stopped.")
