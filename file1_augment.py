import os
import json
import cv2
from glob import glob
from tqdm import tqdm
from copy import deepcopy
import albumentations as A


INPUT_DIR = "data_raw"                # this folder contains raw images
OUTPUT_DIR = "data_augmented"         # this folder is to save the augmented images
IMAGE_SIZE = 1024                     # resizing to 1024 by 1024
NUM_AUGS = 2                          # number of augmented copies


os.makedirs(OUTPUT_DIR, exist_ok=True)


# image is resized to 1024 by 1024 and then randomly flipped, rotated and brightnes increased
transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),           
    A.HorizontalFlip(p=0.5),                   
    A.RandomBrightnessContrast(p=0.5),          
    A.Rotate(limit=15, p=0.5),                 
], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['category_ids']))

def convert_points_to_bbox(points):
    """
    Convert LabelMe polygon points (usually 4) to Pascal VOC format bounding box: [x_min, y_min, x_max, y_max]
    """
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    return [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]

def convert_bbox_to_points(bbox):
    """
    Convert Pascal VOC format [x_min, y_min, x_max, y_max] to 4-point polygon format used in LabelMe
    """
    x_min, y_min, x_max, y_max = bbox
    return [
        [x_min, y_min],
        [x_max, y_min],
        [x_max, y_max],
        [x_min, y_max]
    ]



# finding all JSON files
json_files = glob(os.path.join(INPUT_DIR, "*.json"))

for json_file in tqdm(json_files, desc="Processing"):
    with open(json_file, "r") as f:
        data = json.load(f)

    image_path = os.path.join(INPUT_DIR, data["imagePath"])
    if not os.path.exists(image_path):
        print(f"⚠️ Image not found: {image_path}")
        continue

    image = cv2.imread(image_path)
    original_height, original_width = image.shape[:2]

    bboxes = []
    labels = []
    for shape in data["shapes"]:
        bbox = convert_points_to_bbox(shape["points"])
        bboxes.append(bbox)
        labels.append(shape["label"])

    for i in range(NUM_AUGS):
        try:
            augmented = transform(image=image, bboxes=bboxes, category_ids=labels)
        except Exception as e:
            print(f"❌ Skipping {json_file} due to error: {e}")
            continue

        aug_img = augmented["image"]             
        aug_bboxes = augmented["bboxes"]         # update the  bounding boxes
        aug_labels = augmented["category_ids"]   # update the labels

        # creating a deep copy of the original annotation data
        new_data = deepcopy(data)

        new_filename = os.path.splitext(data["imagePath"])[0] + f"_aug{i}"
        new_image_name = new_filename + ".jpg"
        new_json_name = new_filename + ".json"

        new_data["imagePath"] = new_image_name
        new_data["imageHeight"] = IMAGE_SIZE
        new_data["imageWidth"] = IMAGE_SIZE
        new_data["shapes"] = []  

        # add updated bounding boxes to new JSON files
        for bbox, label in zip(aug_bboxes, aug_labels):
            shape = {
                "label": label,
                "points": convert_bbox_to_points(bbox), 
                "group_id": None,
                "shape_type": "rectangle",
                "flags": {},
                "attributes": {},
                "score": None,
                "description": "",
                "difficult": False,
                "kie_linking": []
            }
            new_data["shapes"].append(shape)

        cv2.imwrite(os.path.join(OUTPUT_DIR, new_image_name), aug_img)

        with open(os.path.join(OUTPUT_DIR, new_json_name), "w") as f:
            json.dump(new_data, f, indent=2)

        print(f"✅ Saved: {new_image_name}, {new_json_name}")
