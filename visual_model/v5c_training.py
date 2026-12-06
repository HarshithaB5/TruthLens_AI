
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from visual_model.model_utils import save_model
from visual_model.visual_classifier import TruthLensVisualClassifier


# --------------------------------------------------
# PATHS
# --------------------------------------------------

SPLIT_CSV = PROJECT_ROOT / "reports" / "v5_dataset_split.csv"
REPORT_DIR = PROJECT_ROOT / "reports"


# --------------------------------------------------
# DATASET SETTINGS
# --------------------------------------------------

IMAGE_SIZE = (224, 224)
FRAME_PREFIX = "dataset_frame_"
FRAMES_PER_VIDEO = 5

CLASS_NAMES = ["Real", "Fake"]
CLASS_TO_INDEX = {
    "real": 0,
    "fake": 1
}


# --------------------------------------------------
# TRAINING SETTINGS
# --------------------------------------------------

BATCH_SIZE = 8
MAX_EPOCHS = 15
PATIENCE = 4
MIN_DELTA = 0.001

RANDOM_SEED = 42

HEAD_LEARNING_RATE = 0.001
BACKBONE_LEARNING_RATE = 0.00001

# V5-C: L2 regularization through Adam weight decay
WEIGHT_DECAY = 0.0001

DECISION_THRESHOLD = 0.5

DEVICE = torch.device("cpu")


# --------------------------------------------------
# EXPERIMENT CONFIGURATION
# --------------------------------------------------

ARM_CONFIGS = {
    "v5c": {
        "fine_tune_layer4": True,
        "description": (
            "V5-C grouped training dataset with partially fine-tuned "
            "ImageNet-pretrained ResNet18 layer4 and classification head, "
            "using L2 regularization through Adam weight decay"
        )
    }
}


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

def set_random_seeds(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------
# TRANSFORMS
# --------------------------------------------------

def build_transforms():

    training_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),

        transforms.RandomHorizontalFlip(p=0.5),

        transforms.ColorJitter(
            brightness=0.1,
            contrast=0.1
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    evaluation_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return training_transform, evaluation_transform


# --------------------------------------------------
# LOAD VIDEO GROUPS
# --------------------------------------------------

def load_video_groups(csv_path=SPLIT_CSV):

    groups = {
        "train": [],
        "validation": []
    }

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"V5 dataset split CSV not found: {csv_path}"
        )

    required_columns = {
        "video_id",
        "label",
        "split",
        "frame_folder"
    }

    with csv_path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                "Split CSV is missing required columns."
            )

        for row in reader:

            split = row["split"].strip().lower()

            # Exclude test and reserved V4 validation partitions.
            if split in ("test", "reserved_v4_validation"):
                continue

            if split not in ("train", "validation"):
                raise ValueError(
                    f"Unexpected split in V5 manifest: {split}"
                )

            label_value = row["label"].strip().lower()

            if label_value not in CLASS_TO_INDEX and label_value not in (
                "0",
                "1"
            ):
                raise ValueError(
                    f"Invalid class label: {label_value}"
                )

            if label_value in CLASS_TO_INDEX:
                label = CLASS_TO_INDEX[label_value]
            else:
                label = int(label_value)

            frame_folder = Path(row["frame_folder"])

            if not frame_folder.is_absolute():
                frame_folder = PROJECT_ROOT / frame_folder

            groups[split].append({
                "video_id": row["video_id"].strip(),
                "label": label,
                "frame_folder": frame_folder
            })

    if not groups["train"] or not groups["validation"]:
        raise RuntimeError(
            "Training or validation split is empty."
        )

    train_ids = {
        item["video_id"] for item in groups["train"]
    }

    validation_ids = {
        item["video_id"] for item in groups["validation"]
    }

    if train_ids & validation_ids:
        raise RuntimeError(
            "Video IDs overlap between train and validation."
        )

    train_folders = {
        str(item["frame_folder"].resolve()).casefold()
        for item in groups["train"]
    }

    validation_folders = {
        str(item["frame_folder"].resolve()).casefold()
        for item in groups["validation"]
    }

    if train_folders & validation_folders:
        raise RuntimeError(
            "Frame folders overlap between train and validation."
        )

    return groups


# --------------------------------------------------
# VIDEO FRAME DATASET
# --------------------------------------------------

class VisualVideoFrameDataset(Dataset):

    def __init__(self, video_groups, image_transform):

        self.samples = []

        for video in video_groups:

            folder = video["frame_folder"]

            if not folder.is_dir():
                raise FileNotFoundError(
                    f"Frame folder not found for "
                    f"{video['video_id']}: {folder}"
                )

            frame_paths = sorted(
                path for path in folder.iterdir()
                if (
                    path.is_file()
                    and path.name.startswith(FRAME_PREFIX)
                    and path.suffix.lower() in (
                        ".jpg",
                        ".jpeg",
                        ".png"
                    )
                )
            )

            if len(frame_paths) != FRAMES_PER_VIDEO:
                raise ValueError(
                    f"{video['video_id']} must have exactly "
                    f"{FRAMES_PER_VIDEO} frames; "
                    f"found {len(frame_paths)}."
                )

            for frame_path in frame_paths:

                self.samples.append((
                    frame_path,
                    video["label"],
                    video["video_id"],
                    image_transform
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        frame_path, label, video_id, image_transform = (
            self.samples[index]
        )

        with Image.open(frame_path) as image:
            image_tensor = image_transform(
                image.convert("RGB")
            )

        return (
            image_tensor,
            torch.tensor(label, dtype=torch.long),
            video_id
        )


# --------------------------------------------------
# DATALOADERS
# --------------------------------------------------

def build_dataloaders(
    csv_path=SPLIT_CSV,
    seed=RANDOM_SEED
):

    groups = load_video_groups(csv_path)

    training_transform, evaluation_transform = (
        build_transforms()
    )

    training_dataset = VisualVideoFrameDataset(
        groups["train"],
        training_transform
    )

    validation_dataset = VisualVideoFrameDataset(
        groups["validation"],
        evaluation_transform
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    training_loader = DataLoader(
        training_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return training_loader, validation_loader


# --------------------------------------------------
# MODEL
# --------------------------------------------------

def build_model(arm, pretrained=True):

    if arm not in ARM_CONFIGS:
        raise ValueError(
            f"Unknown V5-C experiment: {arm}"
        )

    model = TruthLensVisualClassifier(
        num_classes=len(CLASS_NAMES),
        pretrained=pretrained
    )

    # Freeze the entire backbone initially.
    for parameter in model.model.parameters():
        parameter.requires_grad = False

    # Unfreeze classification head.
    for parameter in model.model.fc.parameters():
        parameter.requires_grad = True

    # V5-C: Fine-tune ResNet18 layer4.
    if ARM_CONFIGS[arm]["fine_tune_layer4"]:

        for parameter in model.model.layer4.parameters():
            parameter.requires_grad = True

    return model


# --------------------------------------------------
# OPTIMIZER
# --------------------------------------------------

def build_optimizer(model, arm):

    if arm not in ARM_CONFIGS:
        raise ValueError(
            f"Unknown V5-C experiment: {arm}"
        )

    if ARM_CONFIGS[arm]["fine_tune_layer4"]:

        parameter_groups = [
            {
                "params": model.model.layer4.parameters(),
                "lr": BACKBONE_LEARNING_RATE
            },
            {
                "params": model.model.fc.parameters(),
                "lr": HEAD_LEARNING_RATE
            }
        ]

    else:

        parameter_groups = [
            {
                "params": model.model.fc.parameters(),
                "lr": HEAD_LEARNING_RATE
            }
        ]

    # V5-C difference: L2 regularization.
    optimizer = torch.optim.Adam(
        parameter_groups,
        weight_decay=WEIGHT_DECAY
    )

    return optimizer


# --------------------------------------------------
# TRAINING MODE
# --------------------------------------------------

def set_training_mode(model):

    model.train()

    # Keep BatchNorm statistics fixed.
    for module in model.modules():

        if isinstance(
            module,
            nn.modules.batchnorm._BatchNorm
        ):
            module.eval()


# --------------------------------------------------
# TRAIN ONE EPOCH
# --------------------------------------------------

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion
):

    set_training_mode(model)

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels, _video_ids in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        loss = criterion(logits, labels)

        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        correct += (
            logits.argmax(dim=1) == labels
        ).sum().item()

        total += batch_size

    if total == 0:
        raise RuntimeError(
            "Training dataset is empty."
        )

    return {
        "frame_loss": total_loss / total,
        "frame_accuracy": correct / total
    }


# --------------------------------------------------
# VIDEO PREDICTION AGGREGATION
# --------------------------------------------------

def aggregate_video_predictions(frame_records):

    grouped = defaultdict(
        lambda: {
            "label": None,
            "probabilities": []
        }
    )

    for video_id, label, fake_probability in frame_records:

        label = int(label)
        fake_probability = float(fake_probability)

        if label not in (0, 1):
            raise ValueError(
                f"Invalid label for {video_id}: {label}"
            )

        if (
            not math.isfinite(fake_probability)
            or not (0.0 <= fake_probability <= 1.0)
        ):
            raise ValueError(
                f"Invalid Fake probability for {video_id}: "
                f"{fake_probability}"
            )

        video = grouped[video_id]

        if (
            video["label"] is not None
            and video["label"] != label
        ):
            raise ValueError(
                f"Inconsistent labels for {video_id}."
            )

        video["label"] = label
        video["probabilities"].append(fake_probability)

    results = []

    for video_id in sorted(grouped):

        video = grouped[video_id]
        probabilities = video["probabilities"]

        if len(probabilities) != FRAMES_PER_VIDEO:
            raise ValueError(
                f"{video_id} must have exactly "
                f"{FRAMES_PER_VIDEO} validation frames; "
                f"found {len(probabilities)}."
            )

        fake_probability = (
            sum(probabilities) / len(probabilities)
        )

        results.append({
            "video_id": video_id,
            "label": video["label"],
            "fake_probability": fake_probability,
            "prediction": int(
                fake_probability >= DECISION_THRESHOLD
            )
        })

    if not results:
        raise RuntimeError(
            "No validation video predictions were produced."
        )

    return results


# --------------------------------------------------
# VIDEO-LEVEL METRICS
# --------------------------------------------------

def calculate_video_metrics(video_predictions):

    actual = [
        item["label"] for item in video_predictions
    ]

    predicted = [
        item["prediction"] for item in video_predictions
    ]

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    real_count = sum(
        label == 0 for label in actual
    )

    false_positives = int(matrix[0, 1])

    if real_count == 0:
        raise ValueError(
            "Validation set must contain Real videos."
        )

    probabilities = np.clip(
        np.array([
            item["fake_probability"]
            for item in video_predictions
        ], dtype=np.float64),
        1e-7,
        1.0 - 1e-7
    )

    labels = np.array(
        actual,
        dtype=np.float64
    )

    validation_loss = float(
        np.mean(
            -(
                labels * np.log(probabilities)
                + (1.0 - labels) * np.log(
                    1.0 - probabilities
                )
            )
        )
    )

    return {
        "loss": validation_loss,
        "decision_threshold": DECISION_THRESHOLD,
        "video_count": len(actual),

        "accuracy": float(
            accuracy_score(actual, predicted)
        ),

        "precision": float(
            precision_score(
                actual,
                predicted,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                actual,
                predicted,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                actual,
                predicted,
                zero_division=0
            )
        ),

        "confusion_matrix_real_fake": matrix.tolist(),

        "real_video_count": real_count,

        "false_positives_on_real": false_positives,

        "false_positive_rate_on_real": (
            false_positives / real_count
        )
    }


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def validate_model(model, loader):

    model.eval()

    frame_records = []

    with torch.no_grad():

        for images, labels, video_ids in loader:

            logits = model(
                images.to(DEVICE)
            )

            fake_probabilities = torch.softmax(
                logits,
                dim=1
            )[:, 1]

            for index, video_id in enumerate(video_ids):

                frame_records.append((
                    video_id,
                    int(labels[index].item()),
                    float(
                        fake_probabilities[index].item()
                    )
                ))

    video_predictions = aggregate_video_predictions(
        frame_records
    )

    metrics = calculate_video_metrics(
        video_predictions
    )

    return metrics, video_predictions


# --------------------------------------------------
# OUTPUT PATHS
# --------------------------------------------------

def arm_output_paths(arm):

    if arm not in ARM_CONFIGS:
        raise ValueError(
            f"Unknown V5-C experiment: {arm}"
        )

    return {
        "checkpoint": (
            PROJECT_ROOT
            / "visual_model"
            / "truthlens_visual_v5c.pth"
        ),

        "history": (
            REPORT_DIR
            / "v5c_visual_training_history.json"
        ),

        "validation_metrics": (
            REPORT_DIR
            / "v5c_visual_validation_metrics.json"
        ),

        "config": (
            REPORT_DIR
            / "v5c_visual_training_config.json"
        )
    }


# --------------------------------------------------
# EXPERIMENT CONFIGURATION REPORT
# --------------------------------------------------

def build_experiment_config(
    arm,
    seed=RANDOM_SEED
):

    if arm not in ARM_CONFIGS:
        raise ValueError(
            f"Unknown V5-C experiment: {arm}"
        )

    config = ARM_CONFIGS[arm]

    return {

        "experiment": arm,

        "description": config["description"],

        "split_csv": str(SPLIT_CSV),

        "class_names": CLASS_NAMES,

        "class_mapping": CLASS_TO_INDEX,

        "frames_per_video": FRAMES_PER_VIDEO,

        "image_size": list(IMAGE_SIZE),

        "training_augmentation": {
            "horizontal_flip_probability": 0.5,
            "brightness_factor": [0.9, 1.1],
            "contrast_factor": [0.9, 1.1]
        },

        "validation_preprocessing": (
            "resize, tensor, ImageNet normalize"
        ),

        "batch_size": BATCH_SIZE,

        "max_epochs": MAX_EPOCHS,

        "early_stopping_patience": PATIENCE,

        "minimum_validation_loss_delta": MIN_DELTA,

        "head_learning_rate": HEAD_LEARNING_RATE,

        "backbone_learning_rate": (
            BACKBONE_LEARNING_RATE
            if config["fine_tune_layer4"]
            else None
        ),

        "fine_tune_layer4": (
            config["fine_tune_layer4"]
        ),

        "trainable_layers": [
            "layer4",
            "fc"
        ],

        "backbone_frozen": False,

        "optimizer": "Adam",

        "weight_decay": WEIGHT_DECAY,

        "regularization": (
            "L2 regularization through Adam weight_decay"
        ),

        "decision_threshold_for_validation_metrics": (
            DECISION_THRESHOLD
        ),

        "threshold_tuning": False,

        "checkpoint_selection_metric": (
            "binary cross entropy of per-video mean Fake probability"
        ),

        "seed": seed,

        "device": str(DEVICE)
    }


# --------------------------------------------------
# JSON WRITER
# --------------------------------------------------

def write_json(path, value):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            value,
            file,
            indent=2
        )


# --------------------------------------------------
# TRAINING FUNCTION
# --------------------------------------------------

def run_training(
    arm,
    seed=RANDOM_SEED
):

    if arm not in ARM_CONFIGS:
        raise ValueError(
            f"Unknown V5-C experiment: {arm}"
        )

    # Prevent accidental overwriting of previous results.
    paths = arm_output_paths(arm)

    existing_files = [
        str(path)
        for path in paths.values()
        if path.exists()
    ]

    if existing_files:

        raise FileExistsError(
            "V5-C output files already exist. "
            "Training stopped to protect existing results:\n"
            + "\n".join(existing_files)
        )

    set_random_seeds(seed)

    config = build_experiment_config(
        arm,
        seed
    )

    write_json(
        paths["config"],
        config
    )

    training_loader, validation_loader = (
        build_dataloaders(
            SPLIT_CSV,
            seed
        )
    )

    model = build_model(arm).to(DEVICE)

    optimizer = build_optimizer(
        model,
        arm
    )

    criterion = nn.CrossEntropyLoss()

    history = {
        "config": config,
        "epochs": [],
        "best_epoch": None,
        "best_validation_loss": None
    }

    best_validation_loss = float("inf")

    epochs_without_improvement = 0

    # ----------------------------------------------
    # EPOCH LOOP
    # ----------------------------------------------

    for epoch in range(1, MAX_EPOCHS + 1):

        train_metrics = train_one_epoch(
            model,
            training_loader,
            optimizer,
            criterion
        )

        validation_metrics, _video_predictions = (
            validate_model(
                model,
                validation_loader
            )
        )

        history["epochs"].append({

            "epoch": epoch,

            "training_frame_loss": (
                train_metrics["frame_loss"]
            ),

            "training_frame_accuracy": (
                train_metrics["frame_accuracy"]
            ),

            "validation_video_metrics": (
                validation_metrics
            )
        })

        # ------------------------------------------
        # BEST CHECKPOINT SELECTION
        # ------------------------------------------

        if (
            validation_metrics["loss"]
            < best_validation_loss - MIN_DELTA
        ):

            best_validation_loss = (
                validation_metrics["loss"]
            )

            epochs_without_improvement = 0

            history["best_epoch"] = epoch

            history["best_validation_loss"] = (
                best_validation_loss
            )

            save_model(
                model,
                paths["checkpoint"]
            )

            write_json(
                paths["validation_metrics"],
                {
                    "experiment": arm,

                    "best_epoch": epoch,

                    "checkpoint": str(
                        paths["checkpoint"]
                    ),

                    "metrics": validation_metrics
                }
            )

        else:

            epochs_without_improvement += 1

        write_json(
            paths["history"],
            history
        )

        # ------------------------------------------
        # EPOCH OUTPUT
        # ------------------------------------------

        print(
            f"{arm} epoch {epoch}/{MAX_EPOCHS}: "

            f"train frame loss="
            f"{train_metrics['frame_loss']:.4f}, "

            f"train frame accuracy="
            f"{train_metrics['frame_accuracy']:.4f}, "

            f"validation video loss="
            f"{validation_metrics['loss']:.4f}, "

            f"validation video accuracy="
            f"{validation_metrics['accuracy']:.4f}, "

            f"Real false positives="
            f"{validation_metrics['false_positives_on_real']}/"
            f"{validation_metrics['real_video_count']}"
        )

        # ------------------------------------------
        # EARLY STOPPING
        # ------------------------------------------

        if epochs_without_improvement >= PATIENCE:
            print(
                "Early stopping triggered."
            )
            break

    return {

        "arm": arm,

        "best_epoch": history["best_epoch"],

        "best_validation_loss": (
            history["best_validation_loss"]
        ),

        "paths": paths
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    result = run_training("v5c")

    print("\nV5-C training finished.")

    print(result)
