import mlflow
from ultralytics import YOLO

# ==== CONFIGURATION ====
MODEL = "yolov8n.pt"
DATA_YAML = "data.yaml"
EPOCHS = 100
IMG_SIZE = 1024
PROJECT = "runs/train"
NAME = "yolov8_zyn_model"
BATCH = 16

def train():
    model = YOLO(MODEL)
    mlflow.set_experiment("1024_YOLOv8-Zyn-Detection")


    with mlflow.start_run():
        mlflow.log_param("model", MODEL)
        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_param("img_size", IMG_SIZE)
        mlflow.log_param("batch", BATCH)

        model.train(
            data=DATA_YAML,
            epochs=EPOCHS,
            imgsz=IMG_SIZE,
            project=PROJECT,
            name=NAME,
            batch=BATCH,
            workers=2,
            verbose=True,
            exist_ok=True
        )

        # Log final model directory
        model_path = f"{PROJECT}/{NAME}/weights/best.pt"
        mlflow.log_artifact(model_path, artifact_path="model")

        print(f"✅ Training complete. Model saved to {model_path}")

if __name__ == "__main__":
    train()
