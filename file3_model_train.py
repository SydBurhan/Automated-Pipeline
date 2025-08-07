import mlflow
from ultralytics import YOLO
import os

# ==== CONFIGURATION ====
MODEL = "yolov8n.pt"
DATA_YAML = "data.yaml"
EPOCHS = 100
IMG_SIZE = 1024
PROJECT = "runs/train"
NAME = "yolov8_zyn_model"
BATCH = 16

def train():
    # Let Ultralytics handle its own MLflow run internally
    mlflow.set_experiment("1024_YOLOv8-Zyn-Detection")

    model = YOLO(MODEL)

    # Run training
    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        project=PROJECT,
        name=NAME,
        batch=BATCH,
        workers=2,
        verbose=True,
        exist_ok=True,
    )

    # Manual logging AFTER training completes
    run = mlflow.active_run()
    if run:
        mlflow.log_param("model", MODEL)
        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_param("img_size", IMG_SIZE)
        mlflow.log_param("batch", BATCH)

        model_path = os.path.join(PROJECT, NAME, "weights", "best.pt")
        if os.path.exists(model_path):
            mlflow.log_artifact(model_path, artifact_path="model")
            print(f"✅ Model logged to MLflow: {model_path}")
        else:
            print("⚠️ Model path not found, skipping MLflow artifact logging.")

    print("✅ Training complete.")

if __name__ == "__main__":
    train()
