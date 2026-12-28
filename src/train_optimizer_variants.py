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
    recall_score
)

from data.dataset import create_data_loaders
from models.baseline_cnn import BaselineCNN


# Configuration
SEED = 42
EPOCHS = 15

RESULTS_ROOT = Path("results")
FIGURES_DIR = RESULTS_ROOT / "figures"
METRICS_DIR = RESULTS_ROOT / "metrics"
MODELS_DIR = RESULTS_ROOT / "models"

for folder in [FIGURES_DIR, METRICS_DIR, MODELS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# Optimizer configurations
OPTIMIZERS = {
    "SGD_LR_0001": {
        "type": "SGD",
        "lr": 0.001,
        "momentum": 0.9
    },
    "SGD_LR_01": {
        "type": "SGD",
        "lr": 0.1,
        "momentum": 0.9
    },
    "Adam_LR_001": {
        "type": "Adam",
        "lr": 0.001
    }
}


def set_seed():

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

    return running_loss / total, correct / total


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

    return val_loss, accuracy, precision, recall


def save_history(history, name):

    output_file = METRICS_DIR / f"{name}_history.csv"

    with open(output_file, "w", newline="") as file:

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


def train_optimizer(name, config, device):

    print("\n" + "=" * 60)
    print(f"Starting {name}")
    print("=" * 60)

    # Reset seed for a fair comparison
    set_seed()

    # Same dataset and validation split
    train_loader, val_loader, full_dataset = create_data_loaders()

    model = BaselineCNN(num_classes=len(full_dataset.classes)).to(device)

    criterion = nn.CrossEntropyLoss()

    if config["type"] == "SGD":

        optimizer = optim.SGD(
            model.parameters(),
            lr=config["lr"],
            momentum=config["momentum"]
        )

    else:

        optimizer = optim.Adam(
            model.parameters(),
            lr=config["lr"]
        )

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    best_val_accuracy = 0.0
    best_epoch = 0

    for epoch in range(EPOCHS):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, val_accuracy, precision, recall = evaluate(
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

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy
            best_epoch = epoch + 1

            torch.save(
                {
                    "epoch": best_epoch,
                    "model_state_dict": model.state_dict(),
                    "classes": full_dataset.classes,
                    "best_val_accuracy": best_val_accuracy
                },
                MODELS_DIR / f"{name}_best.pth"
            )

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "classes": full_dataset.classes
            },
            MODELS_DIR / f"{name}_latest.pth"
        )

    save_history(history, name)

    # Training curves
    epochs_range = range(1, EPOCHS + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history["train_loss"], label="Training Loss")
    plt.plot(epochs_range, history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{name} Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history["train_accuracy"], label="Training Accuracy")
    plt.plot(epochs_range, history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{name} Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{name}_training_curves.png")
    plt.close()

    print(f"\n{name} completed!")
    print(f"Best Epoch: {best_epoch}")
    print(f"Best Validation Accuracy: {best_val_accuracy:.4f}")


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)
    print("Epochs:", EPOCHS)

    for name, config in OPTIMIZERS.items():

        train_optimizer(name, config, device)

    print("\n" + "=" * 60)
    print("ALL OPTIMIZER VARIANTS COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    main()