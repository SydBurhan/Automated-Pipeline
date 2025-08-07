import mlflow
import os
from ultralytics import YOLO

# Path to your trained model
model_path = "runs/train/yolov8_zyn_model/weights/best.pt"
mlflow.set_tracking_uri("http://localhost:5000")

# Start MLflow run
with mlflow.start_run(run_name="manual_yolo_log"):
    # Manually log parameters if you remember them
    mlflow.log_param("epochs", 100)
    mlflow.log_param("imgsz", 1024)
    mlflow.log_param("batch", 16)
    mlflow.log_param("model", model_path)

    # Log model file
    mlflow.log_artifact(model_path, artifact_path="model")

    # Optional: Load model and evaluate for metrics
    model = YOLO(model_path)
    metrics = model.val()  # You can also specify `data="your_data.yaml"`

    mlflow.log_metrics({
        "metrics/mAP50": metrics.box.map50,
        "metrics/mAP50-95": metrics.box.map,
        "metrics/precision": metrics.box.precision,
        "metrics/recall": metrics.box.recall,
    })

    print("Model and metrics logged to MLflow.")
