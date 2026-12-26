
import os
from pathlib import Path
from collections import Counter

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


# Dataset location
DATA_DIR = Path(
    os.environ.get(
        "FER_DATA_DIR",
        r"C:\Users\DELL\Downloads\W2 Dataset-20261120\train\train"
    )
)
# Reproducibility
RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
BATCH_SIZE = 64

# Image preprocessing
image_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


def create_data_loaders():

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {DATA_DIR}"
        )

    # Load training images
    full_dataset = datasets.ImageFolder(
        root=str(DATA_DIR),
        transform=image_transform
    )

    # Create stratified train/validation split
    indices = list(range(len(full_dataset)))
    labels = full_dataset.targets

    train_indices, val_indices = train_test_split(
        indices,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels
    )

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, full_dataset


if __name__ == "__main__":

    train_loader, val_loader, full_dataset = create_data_loaders()

    print("\nFER2013 DATASET INFORMATION")
    print("-" * 40)

    print("Classes:", full_dataset.classes)
    print("Total training images:", len(full_dataset))
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))

    print("\nCLASS DISTRIBUTION")
    print("-" * 40)

    class_counts = Counter(full_dataset.targets)

    for class_index, class_name in enumerate(full_dataset.classes):
        print(f"{class_name}: {class_counts[class_index]} images")

    # Check one batch
    images, labels = next(iter(train_loader))

    print("\nBATCH CHECK")
    print("-" * 40)
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Image data type:", images.dtype)

    print("\nDataset loading successful!")
