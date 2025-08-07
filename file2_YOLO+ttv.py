import os
import json
import random
import shutil
from tqdm import tqdm
import cv2

# ========== CONFIGURATION ==========
INPUT_DIR = "data_augmented"
OUTPUT_DIR = "dataset"
SPLITS = {"train": 0.7, "val": 0.2, "test": 0.1}
CLASSES = [
    "logo_damage", "Visibility_hidden_other_items", "backlit_not_functional", "backlit_functional",
    "sheet_damaged", "paint_fade_off", "compartment", "non_compliant", "compartment_damage"
]
# ===================================

def convert_labelme_to_yolo(json_path, img_width, img_height):
    with open(json_path, "r") as f:
        data = json.load(f)

    yolo_lines = []
    for shape in data.get("shapes", []):
        label = shape["label"]
        if label not in CLASSES:
            continue
        class_id = CLASSES.index(label)

        # Handle both "rectangle" shape_type and 2-point shapes
        points = shape.get("points", [])
        if shape.get("shape_type") == "rectangle" or len(points) == 2:
            x1, y1 = points[0]
            x2, y2 = points[1]
            x_min, x_max = min(x1, x2), max(x1, x2)
            y_min, y_max = min(y1, y2), max(y1, y2)

            x_center = ((x_min + x_max) / 2) / img_width
            y_center = ((y_min + y_max) / 2) / img_height
            w = (x_max - x_min) / img_width
            h = (y_max - y_min) / img_height

            yolo_line = f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}"
            yolo_lines.append(yolo_line)

    return yolo_lines

def prepare_dataset():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for split in SPLITS:
        os.makedirs(os.path.join(OUTPUT_DIR, split), exist_ok=True)

    image_paths = [f for f in os.listdir(INPUT_DIR) if f.endswith(".jpg")]
    random.shuffle(image_paths)

    total = len(image_paths)
    train_end = int(SPLITS["train"] * total)
    val_end = train_end + int(SPLITS["val"] * total)

    split_map = {}
    for i, img in enumerate(image_paths):
        if i < train_end:
            split_map[img] = "train"
        elif i < val_end:
            split_map[img] = "val"
        else:
            split_map[img] = "test"

    for img_file in tqdm(image_paths, desc="Processing"):
        json_file = os.path.splitext(img_file)[0] + ".json"
        img_path = os.path.join(INPUT_DIR, img_file)
        json_path = os.path.join(INPUT_DIR, json_file)

        if not os.path.exists(json_path):
            print(f"❌ Skipping {img_file}: JSON not found.")
            continue

        img = cv2.imread(img_path)
        if img is None:
            print(f"❌ Skipping {img_file}: Could not read image.")
            continue
        height, width = img.shape[:2]

        yolo_lines = convert_labelme_to_yolo(json_path, width, height)
        if not yolo_lines:
            print(f"⚠️ Skipping {img_file}: No valid annotations.")
            continue

        # Write .txt file
        base_name = os.path.splitext(img_file)[0]
        txt_filename = base_name + ".txt"
        split = split_map[img_file]
        out_img_path = os.path.join(OUTPUT_DIR, split, img_file)
        out_txt_path = os.path.join(OUTPUT_DIR, split, txt_filename)

        shutil.copy2(img_path, out_img_path)
        with open(out_txt_path, "w") as f:
            f.write("\n".join(yolo_lines))

    print("✅ Dataset ready in 'dataset/train', 'dataset/val', 'dataset/test'")

if __name__ == "__main__":
    prepare_dataset()
