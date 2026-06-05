"""
Data loading utilities for the MNIST image classification project.
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


CLASS_NAMES = [str(number) for number in range(10)]
MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)


def get_data_loaders(batch_size=64, validation_split=0.1, data_dir="data"):
    """
    Download MNIST if needed and create train, validation, and test DataLoaders.
    """

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ]
    )

    full_train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    validation_size = int(len(full_train_dataset) * validation_split)
    train_size = len(full_train_dataset) - validation_size

    generator = torch.Generator().manual_seed(42)
    train_dataset, validation_dataset = random_split(
        full_train_dataset,
        [train_size, validation_size],
        generator=generator,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, validation_loader, test_loader
