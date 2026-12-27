import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from data.dataset import create_data_loaders
from models.baseline_cnn import BaselineCNN


# -----------------------------
# Configuration
# -----------------------------

SEED = 42
EPOCHS = 15
LEARNING_RATE = 0.001

RESULTS_ROOT = Path("results")


FIGURES_DIR = RESULTS_ROOT / "figures"
METRICS_DIR = RESULTS_ROOT / "metrics"
MODELS_DIR = RESULTS_ROOT / "models"

for folder in [FIGURES_DIR, METRICS_DIR, MODELS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# -----------------------------
# Reproducibility
# -----------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# -----------------------------
# Training function
# -----------------------------

def train_one_epoch(model, loader, criterion, optimizer, device):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


# -----------------------------
# Validation function
# -----------------------------

def evaluate(model, loader, criterion, device):

    model.eval()

    running_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    average_loss = running_loss / len(loader.dataset)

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

    return (
        average_loss,
        accuracy,
        precision,
        recall,
        all_labels,
        all_predictions
    )


# -----------------------------
# Save training history
# -----------------------------

def save_history(history):

    history_file = METRICS_DIR / "augmentation_history.csv"

    with open(history_file, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy"
        ])

        for i in range(len(history["train_loss"])):

            writer.writerow([
                i + 1,
                history["train_loss"][i],
                history["train_accuracy"][i],
                history["val_loss"][i],
                history["val_accuracy"][i]
            ])


# -----------------------------
# Main training process
# -----------------------------

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    train_loader, val_loader, full_dataset = create_data_loaders(use_augmentation=True)

    model = BaselineCNN(num_classes=7).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    best_val_accuracy = 0.0
    best_results = None

    print("\nStarting Experiment C - Data Augmentation Training")
    print("-" * 50)

    for epoch in range(EPOCHS):

        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        (
            val_loss,
            val_accuracy,
            val_precision,
            val_recall,
            val_labels,
            val_predictions
        ) = evaluate(
            model, val_loader, criterion, device
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_accuracy:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_accuracy:.4f}",
            flush=True
        )

        # Save latest checkpoint after every epoch
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "classes": full_dataset.classes,
                "best_val_accuracy": best_val_accuracy
            },
            MODELS_DIR / "augmentation_latest.pth"
        )

        # Save best model based on validation accuracy
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            best_results = (
                val_labels.copy(),
                val_predictions.copy(),
                val_precision,
                val_recall
            )

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": full_dataset.classes,
                    "best_val_accuracy": best_val_accuracy,
                    "epoch": epoch + 1
                },
                MODELS_DIR / "augmentation_best.pth"
            )

        # Save history after every epoch
        save_history(history)

    # -----------------------------
    # Training curves
    # -----------------------------

    epochs_range = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history["train_loss"], label="Training Loss")
    plt.plot(epochs_range, history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Experiment C - Augmentation Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history["train_accuracy"], label="Training Accuracy")
    plt.plot(epochs_range, history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Experiment C - Augmentation Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "augmentation_training_curves.png")
    plt.close()

    # -----------------------------
    # Best validation results
    # -----------------------------

    (
        best_labels,
        best_predictions,
        best_precision,
        best_recall
    ) = best_results

    best_accuracy = accuracy_score(best_labels, best_predictions)

    print("\nBEST VALIDATION RESULTS")
    print("-" * 50)
    print(f"Accuracy:  {best_accuracy:.4f}")
    print(f"Precision: {best_precision:.4f}")
    print(f"Recall:    {best_recall:.4f}")

    # -----------------------------
    # Confusion matrix
    # -----------------------------

    cm = confusion_matrix(best_labels, best_predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=full_dataset.classes
    )

    fig, ax = plt.subplots(figsize=(9, 9))

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45
    )

    plt.title("Experiment C - Validation Confusion Matrix")
    plt.tight_layout()

    plt.savefig(FIGURES_DIR / "augmentation_confusion_matrix.png")
    plt.close()

    print("\nTraining completed!")
    print("Best model:", MODELS_DIR / "augmentation_best.pth")
    print("Latest checkpoint:", MODELS_DIR / "augmentation_latest.pth")
    print("Metrics:", METRICS_DIR)
    print("Figures:", FIGURES_DIR)


if __name__ == "__main__":
    main()
