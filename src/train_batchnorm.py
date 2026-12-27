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
from models.batchnorm_cnn import BatchNormCNN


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

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# Reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Training function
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

        predictions = torch.argmax(outputs, dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# Validation function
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

            predictions = torch.argmax(outputs, dim=1)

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

    return (
        val_loss,
        accuracy,
        precision,
        recall,
        all_labels,
        all_predictions
    )


# Save training history
def save_history(history):
    file_path = METRICS_DIR / "batchnorm_history.csv"

    with open(file_path, "w", newline="") as file:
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


# Save training curves
def save_training_curves(history):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_accuracy"], label="Training Accuracy")
    plt.plot(epochs, history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Batch Normalization CNN - Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_loss"], label="Training Loss")
    plt.plot(epochs, history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Batch Normalization CNN - Loss")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "batchnorm_training_curves.png",
        dpi=300
    )

    plt.close()


# Save confusion matrix
def save_confusion_matrix(labels, predictions, classes):
    cm = confusion_matrix(
        labels,
        predictions,
        labels=list(range(len(classes)))
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes
    )

    fig, ax = plt.subplots(figsize=(9, 8))

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        values_format="d"
    )

    plt.title("Batch Normalization CNN - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "batchnorm_confusion_matrix.png",
        dpi=300
    )

    plt.close()


# Main function
def main():
    set_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device, flush=True)

    train_loader, val_loader, full_dataset = create_data_loaders()

    classes = full_dataset.classes

    print("Classes:", classes, flush=True)
    print("Training images:", len(train_loader.dataset), flush=True)
    print("Validation images:", len(val_loader.dataset), flush=True)

    model = BatchNormCNN(num_classes=len(classes)).to(device)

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
    best_epoch = 0

    print("\nStarting Batch Normalization CNN Training", flush=True)
    print("-" * 50, flush=True)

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
            precision,
            recall,
            labels,
            predictions
        ) = evaluate(
            model,
            val_loader,
            criterion,
            device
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

        save_history(history)

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "classes": classes,
                "best_val_accuracy": best_val_accuracy
            },
            MODELS_DIR / "batchnorm_latest.pth"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch + 1

            best_results = (
                labels.copy(),
                predictions.copy(),
                precision,
                recall
            )

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "best_val_accuracy": best_val_accuracy,
                    "epoch": best_epoch
                },
                MODELS_DIR / "batchnorm_best.pth"
            )

    save_history(history)
    save_training_curves(history)

    if best_results is not None:
        labels, predictions, precision, recall = best_results

        save_confusion_matrix(labels, predictions, classes)

        print("\nBEST BATCH NORMALIZATION RESULTS", flush=True)
        print("Best Epoch:", best_epoch, flush=True)
        print(f"Accuracy: {best_val_accuracy:.4f}", flush=True)
        print(f"Precision: {precision:.4f}", flush=True)
        print(f"Recall: {recall:.4f}", flush=True)

    print("\nResults saved successfully.", flush=True)
    print("Figures:", FIGURES_DIR, flush=True)
    print("Metrics:", METRICS_DIR, flush=True)
    print("Models:", MODELS_DIR, flush=True)


if __name__ == "__main__":
    main()