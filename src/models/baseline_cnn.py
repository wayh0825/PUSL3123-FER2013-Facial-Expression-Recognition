
import torch
import torch.nn as nn


class BaselineCNN(nn.Module):

    def __init__(self, num_classes=7):
        super(BaselineCNN, self).__init__()

        # Convolutional layers
        self.features = nn.Sequential(

            # First convolution block
            nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Second convolution block
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Third convolution block
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Fully connected layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":

    # Create model
    model = BaselineCNN(num_classes=7)

    # Test with a sample batch
    sample_input = torch.randn(64, 1, 48, 48)

    output = model(sample_input)

    print("BASELINE CNN MODEL")
    print("-" * 40)

    print("Input shape:", sample_input.shape)
    print("Output shape:", output.shape)

    # Count trainable parameters
    total_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", total_params)

    print("\nModel test successful!")
