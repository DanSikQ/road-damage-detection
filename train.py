import csv
import hashlib
import math
import os
import shutil
from pathlib import Path

import mlflow
import torch
import yaml
from ultralytics import YOLO, settings

ROOT = Path(__file__).resolve().parent
DATA = Path(os.getenv("DATA_DIR", str(ROOT / "dataset/data"))).resolve()
MODELS = ROOT / "models"
RUNS = ROOT / "runs"
MANIFEST = Path(os.getenv("MANIFEST_PATH", str(ROOT / "dataset_manifest.txt")))

MODEL_NAME = os.getenv("MODEL_NAME", "yolo11s.pt")
EPOCHS = int(os.getenv("EPOCHS", "150"))
IMGSZ = int(os.getenv("IMGSZ", "960"))
BATCH = int(os.getenv("BATCH", "4"))
PATIENCE = int(os.getenv("PATIENCE", "30"))
WORKERS = int(os.getenv("WORKERS", "4"))
SEED = int(os.getenv("SEED", "42"))
OPTIMIZER = os.getenv("OPTIMIZER", "AdamW")
LR0 = float(os.getenv("LR0", "0.001"))
TARGET = float(os.getenv("TARGET_MAP50", "0.85"))
RUN_NAME = os.getenv("RUN_NAME", "yolo11s_960_150")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")


def count_images(folder):
    return sum(
        p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        for p in folder.rglob("*")
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available")
    if not 0 < TARGET < 1:
        raise ValueError("TARGET_MAP50 must be between 0 and 1")

    MODELS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "configs").mkdir(exist_ok=True)

    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Missing dataset manifest: {MANIFEST}")

    with (DATA / "data.yaml").open(encoding="utf-8") as f:
        original = yaml.safe_load(f)

    config = {
        "path": str(DATA),
        "train": "images/train",
        "val": "images/valid",
        "test": "images/test",
        "names": original["names"],
    }

    counts = {
        f"{split}_images": count_images(DATA / "images" / split)
        for split in ("train", "valid", "test")
    }
    if any(n == 0 for n in counts.values()):
        raise RuntimeError(f"Empty dataset split: {counts}")

    settings.update({"mlflow": False})
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("RoadDamageDetection")

    params = {
        "epochs": EPOCHS,
        "imgsz": IMGSZ,
        "batch": BATCH,
        "patience": PATIENCE,
        "workers": WORKERS,
        "device": 0,
        "seed": SEED,
        "deterministic": True,
        "pretrained": True,
        "amp": True,
        "optimizer": OPTIMIZER,
        "lr0": LR0,
        "lrf": 0.01,
        "cos_lr": True,
        "warmup_epochs": 3.0,
        "weight_decay": 0.0005,
        "mosaic": 1.0,
        "close_mosaic": min(15, max(0, EPOCHS - 1)),
        "fliplr": 0.5,
        "flipud": 0.0,
        "mixup": 0.0,
        "degrees": 0.0,
        "scale": 0.5,
        "translate": 0.1,
        "plots": True,
        "save": True,
        "cache": False,
        "val": True,
    }

    with mlflow.start_run(run_name=RUN_NAME) as run:
        run_id = run.info.run_id
        config_path = RUNS / "configs" / f"{run_id}.yaml"
        with config_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, sort_keys=False)

        mlflow.set_tag("mlflow.note.content", "RDD2022 road damage detection; select checkpoint by validation mAP@50")
        mlflow.log_params({
            **params,
            **counts,
            "architecture": Path(MODEL_NAME).stem,
            "initial_weights": MODEL_NAME,
            "dataset": "RDD2022",
            "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
            "gpu_name": torch.cuda.get_device_name(0),
            "primary_metric": "mAP50",
            "target_map50": TARGET,
        })
        mlflow.log_artifact(str(config_path), artifact_path="dataset")
        mlflow.log_artifact(str(MANIFEST), artifact_path="dataset")

        print("GPU:", torch.cuda.get_device_name(0))
        print("Dataset:", counts)
        print("MLflow Run ID:", run_id)
        print(f"Goal: validation mAP50 > {TARGET:.4f}")

        model = YOLO(str(MODELS / MODEL_NAME))
        logged_epochs = set()
        best = {"map50": -1.0, "epoch": None}

        def log_epoch(trainer):
            csv_path = Path(trainer.csv)
            if not csv_path.is_file():
                return
            with csv_path.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            if not rows:
                return
            row = {k.strip(): v for k, v in rows[-1].items() if k is not None}
            epoch = int(float(row["epoch"]))
            if epoch in logged_epochs:
                return
            values = {}
            for key, value in row.items():
                if key == "epoch" or value is None:
                    continue
                try:
                    number = float(value)
                except ValueError:
                    continue
                if math.isfinite(number):
                    values[key.replace("(", "").replace(")", "")] = number
            mlflow.log_metrics(values, step=epoch)
            logged_epochs.add(epoch)

            score = values.get("metrics/mAP50B")
            if score is None:
                raise RuntimeError(f"mAP50 column not found: {list(row)}")
            if score > best["map50"]:
                last = Path(trainer.last)
                if not last.is_file():
                    raise RuntimeError(f"Checkpoint not saved: {last}")
                selected = last.parent / "best_map50.pt"
                shutil.copy2(last, selected)
                best.update(map50=score, epoch=epoch)
                print(f"New best mAP50: {score:.4f} (epoch {epoch})")
            mlflow.log_metric("best_map50_so_far", best["map50"], step=epoch)
            print(f"Epoch {epoch}: mAP50={score:.4f}; target={TARGET:.4f}")

        model.add_callback("on_fit_epoch_end", log_epoch)
        model.train(
            data=str(config_path),
            project=str(RUNS),
            name=run_id,
            exist_ok=False,
            **params,
        )

        save_dir = Path(model.trainer.save_dir)
        selected = save_dir / "weights" / "best_map50.pt"
        if best["epoch"] is None or not selected.is_file():
            raise RuntimeError("No mAP50 checkpoint was saved")

        # Re-evaluate the selected checkpoint on validation, never on test.
        selected_model = YOLO(str(selected))
        metrics = selected_model.val(
            data=str(config_path),
            split="val",
            imgsz=IMGSZ,
            batch=BATCH,
            device=0,
            workers=WORKERS,
            plots=True,
            project=str(save_dir),
            name="map50_validation",
            exist_ok=True,
        )
        score = float(metrics.box.map50)
        reached = score > TARGET
        mlflow.log_metrics({
            "best_epoch_map50": best["map50"],
            "best_map50_epoch": best["epoch"],
            "selected_val_mAP50": score,
            "selected_val_mAP50_95": float(metrics.box.map),
            "selected_val_precision": float(metrics.box.mp),
            "selected_val_recall": float(metrics.box.mr),
            "target_reached": int(reached),
        })
        mlflow.set_tag("selected_weights", "weights/best_map50.pt")
        mlflow.log_artifacts(str(save_dir), artifact_path="training_results")
        print(f"Selected epoch: {best['epoch']}")
        print(f"Final validation mAP50: {score:.4f}")
        print(f"Target reached: {reached}")
        print("MLflow Run ID:", run_id)
        print("Selected weights:", selected)
        print("Training complete")


if __name__ == "__main__":
    main()
