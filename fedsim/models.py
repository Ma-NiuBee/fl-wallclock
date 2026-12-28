"""Tiny models that train on CPU within seconds per round."""
import torch.nn as nn


class MLP(nn.Module):
    """2-hidden-layer MLP for 1x28x28 inputs (MNIST / FashionMNIST)."""

    def __init__(self, in_dim=784, hidden=(256, 128), num_classes=10):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1))


class SmallCNN(nn.Module):
    """2-conv + 2-fc CNN for 3x32x32 inputs (CIFAR-10)."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 8 * 8, 256), nn.ReLU(), nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(kind: str, num_classes: int = 10) -> nn.Module:
    if kind == "mlp":
        return MLP(num_classes=num_classes)
    if kind == "cnn":
        return SmallCNN(num_classes=num_classes)
    raise ValueError(f"unknown model kind: {kind}")
