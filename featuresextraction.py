import os
import cv2
import csv
import numpy as np
import mediapipe as mp

# ============================================================
# SETTINGS
# ============================================================

DATASET_DIR = "dataset"  # Main dataset folder containing gesture subfolders
OUTPUT_CSV = "gesture_features.csv"

# Lower this if detection is difficult
MIN_DETECTION_CONFIDENCE = 0.25

# ============================================================
# MEDIAPIPE
# ============================================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=MIN_DETECTION_CONFIDENCE
)

# ============================================================
# CSV HEADER
# ============================================================

header = ["label"]

# 21 landmarks
for i in range(21):
    header.append(f"x{i}")
    header.append(f"y{i}")
    header.append(f"z{i}")

# ============================================================
# IMAGE LOADING
# Supports Kannada/Unicode filenames
# ============================================================

def read_image_unicode(path):
    try:
        # This works better than cv2.imread()
        # for filenames containing ē, ī, ō, etc.
        data = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return image
    except Exception as e:
        print("Error reading:", path)
        print(e)
        return None

# ============================================================
# IMAGE ENHANCEMENT
# ============================================================

def enhance_image(image):
    # Resize small images
    height, width = image.shape[:2]
    scale = 3
    image = cv2.resize(
        image,
        (width * scale, height * scale),
        interpolation=cv2.INTER_CUBIC
    )

    # Convert to LAB
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Improve contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)

    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    return enhanced

# ============================================================
# NORMALIZE LANDMARKS
# ============================================================

def extract_landmarks(hand_landmarks):
    landmarks = []

    # Wrist = landmark 0
    wrist = hand_landmarks.landmark[0]

    # First collect coordinates relative to wrist
    coordinates = []

    for landmark in hand_landmarks.landmark:
        x = landmark.x - wrist.x
        y = landmark.y - wrist.y
        z = landmark.z - wrist.z
        coordinates.append([x, y, z])

    # Find maximum distance for scale normalization
    max_distance = 0
    for x, y, z in coordinates:
        distance = np.sqrt(x * x + y * y + z * z)
        if distance > max_distance:
            max_distance = distance

    # Avoid division by zero
    if max_distance == 0:
        max_distance = 1

    # Normalize
    for x, y, z in coordinates:
        landmarks.extend([
            x / max_distance,
            y / max_distance,
            z / max_distance
        ])

    return landmarks

# ============================================================
# GET ALL IMAGES FROM ALL SUBFOLDERS
# ============================================================

def get_all_images(dataset_dir):
    """Recursively get all images from all subfolders"""
    image_files = []
    
    # Walk through all subdirectories
    for root, dirs, files in os.walk(dataset_dir):
        # Skip the root directory itself (we only want subfolders)
        if root == dataset_dir:
            continue
            
        # Get the folder name as label
        label = os.path.basename(root)
        
        # Filter image files
        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                image_files.append({
                    'path': os.path.join(root, file),
                    'label': label,
                    'filename': file
                })
    
    return image_files

# ============================================================
# PROCESS IMAGES
# ============================================================

print()
print("============================================")
print("Kannada Gesture Feature Extraction")
print("============================================")

# Check if dataset directory exists
if not os.path.exists(DATASET_DIR):
    print(f"❌ ERROR: Dataset directory '{DATASET_DIR}' not found!")
    print("Please make sure you have created the dataset folder with gesture subfolders.")
    exit(1)

# Get all images from all subfolders
all_images = get_all_images(DATASET_DIR)

if not all_images:
    print(f"❌ No images found in '{DATASET_DIR}' subfolders!")
    print("Please make sure you have images in subfolders like:")
    print("  dataset/gesture_name/image.jpg")
    exit(1)

print(f"Found {len(all_images)} images in {len(set(img['label'] for img in all_images))} gesture folders")
print()

# Group images by label for better progress tracking
images_by_label = {}
for img in all_images:
    label = img['label']
    if label not in images_by_label:
        images_by_label[label] = []
    images_by_label[label].append(img)

print("Gestures found:")
for label, imgs in images_by_label.items():
    print(f"  - {label}: {len(imgs)} images")
print()

rows = []
failed_images = []
successful_count = 0

# Process each image
for idx, image_info in enumerate(all_images, 1):
    filename = image_info['filename']
    label = image_info['label']
    image_path = image_info['path']
    
    print(f"\n[{idx}/{len(all_images)}] Processing: {label}/{filename}")

    # --------------------------------------------------------
    # Read image
    # --------------------------------------------------------
    image = read_image_unicode(image_path)

    if image is None:
        print("❌ Could not read image")
        failed_images.append(image_path)
        continue

    # --------------------------------------------------------
    # Try original image first
    # --------------------------------------------------------
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    # --------------------------------------------------------
    # If detection fails, try enhanced image
    # --------------------------------------------------------
    if not results.multi_hand_landmarks:
        print("  ⚠️ Original image: no hand detected, trying enhanced...")
        
        enhanced = enhance_image(image)
        rgb_enhanced = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_enhanced)

    # --------------------------------------------------------
    # Still no hand?
    # --------------------------------------------------------
    if not results.multi_hand_landmarks:
        print("  ❌ HAND NOT DETECTED")
        
        # Save enhanced image for inspection
        debug_dir = "debug_images"
        os.makedirs(debug_dir, exist_ok=True)
        
        # Create subfolder for the label in debug
        debug_label_dir = os.path.join(debug_dir, label)
        os.makedirs(debug_label_dir, exist_ok=True)
        
        debug_path = os.path.join(debug_label_dir, filename)
        cv2.imwrite(debug_path, enhance_image(image))
        
        failed_images.append(image_path)
        continue

    # --------------------------------------------------------
    # Hand detected
    # --------------------------------------------------------
    print("  ✅ Hand detected!")
    
    hand_landmarks = results.multi_hand_landmarks[0]

    # --------------------------------------------------------
    # Extract normalized landmarks
    # --------------------------------------------------------
    features = extract_landmarks(hand_landmarks)

    # label + 63 features
    row = [label] + features
    rows.append(row)
    successful_count += 1

# ============================================================
# WRITE CSV
# ============================================================

if rows:
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    
    print("\n" + "=" * 50)
    print("✅ CSV saved successfully!")
    print(f"   File: {OUTPUT_CSV}")
    print(f"   Rows: {len(rows)}")
else:
    print("\n" + "=" * 50)
    print("❌ No features extracted! CSV not created.")

# ============================================================
# SUMMARY
# ============================================================

hands.close()

print("\n" + "=" * 50)
print("FEATURE EXTRACTION COMPLETE")
print("=" * 50)
print(f"Total images processed: {len(all_images)}")
print(f"✅ Successful: {successful_count}")
print(f"❌ Failed: {len(failed_images)}")
print()
print(f"CSV saved as: {OUTPUT_CSV}")
print(f"Features per image: 63 (21 landmarks × 3 coordinates)")
print()

# Show per-label statistics
if successful_count > 0:
    print("Per-gesture statistics:")
    label_counts = {}
    for row in rows:
        label = row[0]
        label_counts[label] = label_counts.get(label, 0) + 1
    
    for label, count in label_counts.items():
        print(f"  - {label}: {count} images")
    
    # Show failed labels
    if failed_images:
        print("\nFailed images (check debug_images folder):")
        failed_labels = {}
        for path in failed_images:
            label = os.path.basename(os.path.dirname(path))
            failed_labels[label] = failed_labels.get(label, 0) + 1
        for label, count in failed_labels.items():
            print(f"  - {label}: {count} failed")

print("=" * 50)