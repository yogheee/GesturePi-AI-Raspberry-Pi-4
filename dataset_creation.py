import cv2
import mediapipe as mp
import os
import time

# -----------------------------
# Configuration
# -----------------------------
DATASET_DIR = "dataset"  # Main dataset folder
os.makedirs(DATASET_DIR, exist_ok=True)

# Number of images per gesture
IMAGES_PER_GESTURE = 200

# -----------------------------
# MediaPipe setup
# -----------------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# -----------------------------
# Camera
# -----------------------------
cap = cv2.VideoCapture(0)

image_count = 0
current_gesture = 0
gesture_name = ""

print("=" * 50)
print("KANNADA GESTURE DATASET COLLECTION")
print("=" * 50)
print(f"Will capture {IMAGES_PER_GESTURE} images per gesture")
print()
print("Controls:")
print("  SPACE - Capture current gesture")
print("  N     - Next gesture (after capturing all images)")
print("  Q     - Quit")
print("=" * 50)

# Ask for gesture name before starting
while True:
    gesture_name = input("Enter gesture name (e.g., 'one', 'two', 'namaste'): ").strip()
    if gesture_name:
        break
    print("Please enter a valid gesture name.")

# Create folder for current gesture
gesture_folder = os.path.join(DATASET_DIR, gesture_name)
os.makedirs(gesture_folder, exist_ok=True)

print(f"\nStarting collection for gesture: {gesture_name}")
print(f"Images will be saved in: {gesture_folder}")
print(f"Press SPACE to capture images. Need {IMAGES_PER_GESTURE} images.\n")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Could not access camera.")
        break

    # Flip for a natural mirror view
    frame = cv2.flip(frame, 1)

    # MediaPipe expects RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    display_frame = frame.copy()

    # --------------------------------
    # Detect hands
    # --------------------------------
    if results.multi_hand_landmarks:

        h, w, _ = frame.shape

        all_x = []
        all_y = []

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw landmarks
            mp_drawing.draw_landmarks(
                display_frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Collect landmark coordinates
            for landmark in hand_landmarks.landmark:
                x = int(landmark.x * w)
                y = int(landmark.y * h)

                all_x.append(x)
                all_y.append(y)

        # --------------------------------
        # Bounding box around both hands
        # --------------------------------
        x_min = max(0, min(all_x) - 30)
        y_min = max(0, min(all_y) - 30)
        x_max = min(w, max(all_x) + 30)
        y_max = min(h, max(all_y) + 30)

        # Draw bounding box
        cv2.rectangle(
            display_frame,
            (x_min, y_min),
            (x_max, y_max),
            (0, 255, 0),
            2
        )

        # Display status
        progress_text = f"Gesture: {gesture_name} | Progress: {image_count}/{IMAGES_PER_GESTURE}"
        cv2.putText(
            display_frame,
            progress_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display_frame,
            "Hands detected - Press SPACE to capture",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    else:
        cv2.putText(
            display_frame,
            "Show your hands",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        # Show progress even when no hands
        progress_text = f"Gesture: {gesture_name} | Progress: {image_count}/{IMAGES_PER_GESTURE}"
        cv2.putText(
            display_frame,
            progress_text,
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

    # Show camera
    cv2.imshow("Kannada Gesture Capture", display_frame)

    key = cv2.waitKey(1) & 0xFF

    # --------------------------------
    # Capture gesture
    # --------------------------------
    if key == 32:  # SPACE

        if results.multi_hand_landmarks:

            # Crop only the hands
            hand_crop = frame[y_min:y_max, x_min:x_max]

            if hand_crop.size > 0:

                # Check if we've reached the limit
                if image_count < IMAGES_PER_GESTURE:
                    filename = os.path.join(
                        gesture_folder,
                        f"{gesture_name}_{image_count:04d}.jpg"
                    )

                    cv2.imwrite(filename, hand_crop)

                    print(f"Saved: {filename} ({image_count + 1}/{IMAGES_PER_GESTURE})")

                    image_count += 1

                    # Check if we've collected all images
                    if image_count >= IMAGES_PER_GESTURE:
                        print(f"\n✅ Completed collection for '{gesture_name}'!")
                        print(f"Total images: {image_count}")
                        print("\nPress 'N' to start next gesture or 'Q' to quit.")
                else:
                    print(f"⚠️ Already captured {IMAGES_PER_GESTURE} images for this gesture!")
                    print("Press 'N' to start a new gesture or 'Q' to quit.")

        else:
            print("No hand detected. Please show your hands.")

    # --------------------------------
    # Next gesture
    # --------------------------------
    elif key == ord("n"):

        if image_count >= IMAGES_PER_GESTURE:
            # Ask for next gesture name
            next_gesture = input("\nEnter next gesture name: ").strip()

            if next_gesture:
                # Reset counter and update gesture name
                gesture_name = next_gesture
                gesture_folder = os.path.join(DATASET_DIR, gesture_name)
                os.makedirs(gesture_folder, exist_ok=True)
                image_count = 0

                print(f"\n🔄 Starting new gesture: {gesture_name}")
                print(f"Images will be saved in: {gesture_folder}")
                print(f"Need {IMAGES_PER_GESTURE} images. Press SPACE to capture.\n")
            else:
                print("Please enter a valid gesture name.")
        else:
            print(f"⚠️ Need to capture all {IMAGES_PER_GESTURE} images first!")
            print(f"Current progress: {image_count}/{IMAGES_PER_GESTURE}")

    # Quit
    elif key == ord("q"):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
hands.close()

print("\n" + "=" * 50)
print("📊 COLLECTION SUMMARY")
print("=" * 50)
print(f"Saved gesture: {gesture_name}")
print(f"Total images captured: {image_count}")
print(f"Location: {os.path.abspath(gesture_folder)}")
print("\n✅ Dataset collection finished!")
print("=" * 50)