import mlflow
from ultralytics import YOLO

def train():
    # Start a new MLflow run safely
    with mlflow.start_run(run_name="yolov8_zyn_training", nested=True):
        mlflow.log_param("epochs", 100)
        mlflow.log_param("imgsz", 1024)
        mlflow.log_param("model", "yolov8n.pt")

        model = YOLO("yolov8n.pt")
        model.train(
            data="data.yaml",
            epochs=100,
            imgsz=1024,
            project="runs/train",
            name="yolov8_zyn_model",
            # Ultralytics will automatically detect MLflow and log to it
        )

if __name__ == "__main__":
    train()
