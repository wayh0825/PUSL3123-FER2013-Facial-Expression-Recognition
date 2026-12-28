import torch
import csv

from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score

from data.dataset import create_data_loaders
from models.baseline_cnn import BaselineCNN
from models.dropout_cnn import DropoutCNN
from models.batchnorm_cnn import BatchNormCNN


# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "results" / "models"
METRICS_DIR = ROOT_DIR / "results" / "metrics"

METRICS_DIR.mkdir(parents=True, exist_ok=True)


# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Experiments and model architectures
experiments = {
    "Baseline": (BaselineCNN, "baseline_best.pth"),
    "Dropout": (DropoutCNN, "dropout_best.pth"),
    "Batch Normalization": (BatchNormCNN, "batchnorm_best.pth"),
    "Data Augmentation": (BaselineCNN, "augmentation_best.pth"),

    "SGD Optimizer (LR 0.01)": (BaselineCNN, "optimizer_best.pth"),
    "SGD Optimizer (LR 0.001)": (BaselineCNN, "SGD_LR_0001_best.pth"),
    "SGD Optimizer (LR 0.1)": (BaselineCNN, "SGD_LR_01_best.pth"),
    "Adam Optimizer (LR 0.001)": (BaselineCNN, "Adam_LR_001_best.pth")
}

def evaluate_model(model, loader):

    model.eval()

    all_labels = []
    all_predictions = []
    total_loss = 0

    criterion = torch.nn.CrossEntropyLoss()

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_predictions)

    precision = precision_score(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0
    )

    val_loss = total_loss / len(loader.dataset)

    return accuracy, precision, recall, val_loss


def main():

    print("Using device:", device)

    # Same validation split for all experiments
    _, val_loader, dataset = create_data_loaders()

    results = []

    for name, (model_class, checkpoint_name) in experiments.items():

        print(f"\nEvaluating {name}...")

        checkpoint_path = MODEL_DIR / checkpoint_name

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False
        )

        model = model_class(
            num_classes=len(dataset.classes)
        ).to(device)

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        accuracy, precision, recall, val_loss = evaluate_model(
            model,
            val_loader
        )

        epoch = checkpoint["epoch"]

        results.append({
            "experiment": name,
            "best_epoch": epoch,
            "val_accuracy": accuracy,
            "val_precision": precision,
            "val_recall": recall,
            "val_loss": val_loss
        })

        print(f"Best Epoch: {epoch}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")

    # Save consolidated results
    output_file = METRICS_DIR / "experiment_comparison.csv"

    with open(output_file, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "experiment",
                "best_epoch",
                "val_accuracy",
                "val_precision",
                "val_recall",
                "val_loss"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nAll experiments evaluated successfully!")
    print("Comparison saved to:", output_file)


if __name__ == "__main__":
    main()