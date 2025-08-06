import os
import json
import random
import shutil
from glob import glob
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ========== CONFIGURATION ==========
BASE_DIR = "."
INPUT_DIR = os.path.join(BASE_DIR, "data_augmented")
OUTPUT_DIR = os.path.join(BASE_DIR, "dataset")

SPLIT_RATIOS = {
    "train": 0.7,
    "val": 0.2,
    "test": 0.1
}

YOLO_LABELS = {}  # Mapping: label_name -> class_id
image_extensions = [".jpg", ".jpeg", ".png"]

# ========== HELPER FUNCTIONS ==========
def convert_labelme_to_yolo(json_path, img_width, img_height):
    with open(json_path) as f:
        data = json.load(f)
    
    yolo_lines = []
    for shape in data["shapes"]:
        label = shape["label"]
        if label not in YOLO_LABELS:
            YOLO_LABELS[label] = len(YOLO_LABELS)

        class_id = YOLO_LABELS[label]

        points = shape["points"]
        if len(points) != 2:
            continue

        x1, y1 = points[0]
        x2, y2 = points[1]

        # Bounding box
        cx = (x1 + x2) / 2 / img_width
        cy = (y1 + y2) / 2 / img_height
        w = abs(x2 - x1) / img_width
        h = abs(y2 - y1) / img_height

        yolo_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    
    return "\n".join(yolo_lines)

def get_image_size(image_path):
    import cv2
    img = cv2.imread(image_path)
    return img.shape[1], img.shape[0]  # width, height

def make_dirs():
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(OUTPUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "labels", split), exist_ok=True)

# ========== MAIN ==========
def main():
    make_dirs()

    image_paths = [p for p in glob(os.path.join(INPUT_DIR, "*")) if os.path.splitext(p)[-1].lower() in image_extensions]

    # Split into train/val/test
    train_val, test = train_test_split(image_paths, test_size=SPLIT_RATIOS["test"], random_state=42)
    train, val = train_test_split(train_val, test_size=SPLIT_RATIOS["val"] / (SPLIT_RATIOS["train"] + SPLIT_RATIOS["val"]), random_state=42)

    splits = {
        "train": train,
        "val": val,
        "test": test
    }

    for split, paths in splits.items():
        for img_path in tqdm(paths, desc=f"Processing {split}"):
            filename = os.path.basename(img_path)
            name, _ = os.path.splitext(filename)

            json_path = os.path.join(INPUT_DIR, f"{name}.json")
            if not os.path.exists(json_path):
                continue

            w, h = get_image_size(img_path)
            yolo_txt = convert_labelme_to_yolo(json_path, w, h)

            # Write .txt label file
            txt_path = os.path.join(OUTPUT_DIR, "labels", split, f"{name}.txt")
            with open(txt_path, "w") as f:
                f.write(yolo_txt)

            # Copy image
            shutil.copy(img_path, os.path.join(OUTPUT_DIR, "images", split, filename))

    print(f"\n✅ Conversion complete. Classes: {YOLO_LABELS}")

if __name__ == "__main__":
    main()
