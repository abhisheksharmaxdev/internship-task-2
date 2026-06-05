"""
CNN model built from scratch using PyTorch nn.Module.
"""

import torch.nn as nn


class CNNClassifier(nn.Module):
    """
    Simple convolutional neural network for MNIST digit classification.
    """

    def __init__(self, num_classes=10):
        super(CNNClassifier, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        """
        Return raw logits. CrossEntropyLoss handles Softmax internally.
        """

        x = self.features(x)
        x = self.classifier(x)
        return x
