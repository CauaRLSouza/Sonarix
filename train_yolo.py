
from ultralytics import YOLO
from pathlib import Path


def main():

    base_dir = Path(__file__).resolve().parent

    dataset = base_dir / "dataset" / "data.yaml"

    model = YOLO("yolov8n.pt")

    model.train(
        data=str(dataset),
        epochs=30,
        imgsz=320,
        batch=4,
        device="cpu",
        workers=0,
        cache=False,
        patience=10,
        pretrained=True,
        optimizer="auto",
        seed=42,
        plots=True,
        save=True,
        project=str(base_dir / "runs"),
        name="sertaneural_v1"
    )


if __name__ == "__main__":
    main()
