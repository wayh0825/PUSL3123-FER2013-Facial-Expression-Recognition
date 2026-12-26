
import os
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
from models.dropout_cnn import DropoutCNN


# Configuration
SEED = 42
EPOCHS = 15
LEARNING_RATE = 0.001

RESULTS_ROOT = Path(
    "/content/drive/MyDrive/Emotion project/FER2013_results"
)

FIGURES_DIR = RESULTS_ROOT / "figures"
METRICS_DIR = RESULTS_ROOT / "metrics"
MODELS_DIR = RESULTS_ROOT / "models"

for folder in [FIGURES_DIR, METRICS_DIR, MODELS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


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

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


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

    val_loss = running_loss / len(loader.dataset)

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

    return val_loss, accuracy, precision, recall, all_labels, all_predictions


def save_history(history):

    csv_path = METRICS_DIR / "dropout_history.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history.keys()
        )

        writer.writeheader()

        for i in range(len(history["epoch"])):

            row = {
                key: values[i]
                for key, values in history.items()
            }

            writer.writerow(row)


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)
    print("\nStarting Dropout CNN Training")
    print("-" * 50)

    train_loader, val_loader, full_dataset = create_data_loaders()

    model = DropoutCNN(
        num_classes=len(full_dataset.classes)
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = {
        "epoch": [],
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_precision": [],
        "val_recall": []
    }

    best_val_accuracy = 0.0
    best_results = None

    for epoch in range(EPOCHS):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        (
            val_loss,
            val_accuracy,
            val_precision,
            val_recall,
            labels,
            predictions
        ) = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        history["val_precision"].append(val_precision)
        history["val_recall"].append(val_recall)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_accuracy:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_accuracy:.4f}",
            flush=True
        )

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "classes": full_dataset.classes,
                "best_val_accuracy": best_val_accuracy
            },
            MODELS_DIR / "dropout_latest.pth"
        )

        save_history(history)

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            best_results = (
                val_precision,
                val_recall,
                labels,
                predictions,
                epoch + 1
            )

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": full_dataset.classes,
                    "best_val_accuracy": best_val_accuracy,
                    "epoch": epoch + 1
                },
                MODELS_DIR / "dropout_best.pth"
            )

    # Training curves

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history["epoch"], history["train_loss"], label="Training Loss")
    axes[0].plot(history["epoch"], history["val_loss"], label="Validation Loss")
    axes[0].set_title("Dropout CNN Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(history["epoch"], history["train_accuracy"], label="Training Accuracy")
    axes[1].plot(history["epoch"], history["val_accuracy"], label="Validation Accuracy")
    axes[1].set_title("Dropout CNN Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "dropout_training_curves.png")
    plt.close()

    # Best validation confusion matrix

    precision, recall, labels, predictions, best_epoch = best_results

    cm = confusion_matrix(
        labels,
        predictions,
        labels=list(range(len(full_dataset.classes)))
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=full_dataset.classes
    )

    fig, ax = plt.subplots(figsize=(9, 8))
    display.plot(ax=ax, cmap="Blues", xticks_rotation=45)
    ax.set_title("Dropout CNN - Validation Confusion Matrix")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "dropout_confusion_matrix.png")
    plt.close()

    print("\nBEST DROPOUT VALIDATION RESULTS")
    print("-" * 50)
    print(f"Best Epoch: {best_epoch}")
    print(f"Accuracy:  {best_val_accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")

    print("\nTraining completed!")
    print("Best model:", MODELS_DIR / "dropout_best.pth")
    print("Latest checkpoint:", MODELS_DIR / "dropout_latest.pth")
    print("Metrics:", METRICS_DIR)
    print("Figures:", FIGURES_DIR)


if __name__ == "__main__":
    main()

