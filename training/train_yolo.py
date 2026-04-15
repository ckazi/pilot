"""YOLOv8 training script for the L2 Spoiler bot.

Trains a YOLOv8n or YOLOv8s model on a custom dataset of annotated game
screenshots.  The dataset must be in YOLO format::

    training/dataset/
    ├── images/
    │   ├── train/
    │   └── val/
    ├── labels/
    │   ├── train/
    │   └── val/
    └── data.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from loguru import logger


_DEFAULT_DATA_YAML = """
# YOLOv8 dataset config
path: {dataset_path}
train: images/train
val: images/val

nc: 5
names:
  0: mob
  1: npc
  2: player
  3: loot_item
  4: dead_mob
"""


def create_data_yaml(dataset_dir: str = "training/dataset") -> Path:
    """Generate ``data.yaml`` for the dataset if it doesn't exist."""
    dataset_path = Path(dataset_dir).resolve()
    yaml_path = dataset_path / "data.yaml"
    if yaml_path.exists():
        logger.info("data.yaml already exists at {}", yaml_path)
        return yaml_path

    content = _DEFAULT_DATA_YAML.format(dataset_path=dataset_path)
    yaml_path.write_text(content.strip())
    logger.info("Created {}", yaml_path)
    return yaml_path


def train(
    data_yaml: str = "training/dataset/data.yaml",
    model_size: str = "yolov8n",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    project: str = "training/runs",
    name: str = "l2_spoiler",
) -> None:
    """Train a YOLOv8 model.

    Parameters
    ----------
    data_yaml : path to the dataset YAML file.
    model_size : ``yolov8n``, ``yolov8s``, ``yolov8m``, etc.
    epochs : number of training epochs.
    imgsz : input image size (pixels, square).
    batch : batch size (reduce if GPU memory is limited).
    project : output directory for runs.
    name : experiment name.
    """
    try:
        from ultralytics import YOLO  # type: ignore[import-untyped]
    except ImportError:
        logger.error("ultralytics is not installed.  pip install ultralytics")
        return

    model = YOLO(f"{model_size}.pt")
    logger.info("Starting training: model={}, epochs={}, imgsz={}", model_size, epochs, imgsz)

    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project,
        name=name,
        patience=20,
        save=True,
        save_period=10,
        plots=True,
        verbose=True,
    )

    logger.info("Training complete — weights saved to {}/{}/weights/", project, name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8 model for L2 bot")
    parser.add_argument("--data", default="training/dataset/data.yaml", help="Path to data.yaml")
    parser.add_argument("--model", default="yolov8n", help="Model size (yolov8n, yolov8s, ...)")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    args = parser.parse_args()

    create_data_yaml()
    train(
        data_yaml=args.data,
        model_size=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )


if __name__ == "__main__":
    main()
