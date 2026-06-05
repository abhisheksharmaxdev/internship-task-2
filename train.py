"""
Train the CNN image classification model on MNIST.

Run:
    python train.py
"""

import argparse
import json
import os
import subprocess
import sys


if sys.version_info >= (3, 13):
    print("Restarting with Python 3.12 for PyTorch compatibility...")
    completed_process = subprocess.run(["py", "-3.12", *sys.argv], check=False)
    sys.exit(completed_process.returncode)


import torch
import torch.nn as nn
import torch.optim as optim

from data_loader import get_data_loaders
from model import CNNClassifier
from visualize import plot_training_history


def get_device():
    """Use GPU if available, otherwise use CPU."""

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_correct_predictions(outputs, labels):
    """Count how many predictions are correct in one batch."""

    _, predicted = torch.max(outputs, 1)
    return (predicted == labels).sum().item()


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """Train the model for one epoch."""

    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        correct_predictions += count_correct_predictions(outputs, labels)
        total_predictions += labels.size(0)

    return running_loss / total_predictions, correct_predictions / total_predictions


def validate(model, validation_loader, criterion, device):
    """Evaluate the model on the validation set."""

    model.eval()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0

    with torch.no_grad():
        for images, labels in validation_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * labels.size(0)
            correct_predictions += count_correct_predictions(outputs, labels)
            total_predictions += labels.size(0)

    return running_loss / total_predictions, correct_predictions / total_predictions


def train_model(epochs=5, batch_size=64, learning_rate=0.001):
    """Complete training pipeline."""

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    device = get_device()
    print(f"Using device: {device}")

    train_loader, validation_loader, _ = get_data_loaders(batch_size=batch_size)

    model = CNNClassifier(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    history = {
        "train_loss": [],
        "validation_loss": [],
        "train_accuracy": [],
        "validation_accuracy": [],
    }

    best_validation_accuracy = 0.0

    for epoch in range(epochs):
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )
        validation_loss, validation_accuracy = validate(
            model,
            validation_loader,
            criterion,
            device,
        )

        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_accuracy"].append(validation_accuracy)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.4f} "
            f"Validation Loss: {validation_loss:.4f}, Validation Acc: {validation_accuracy:.4f}"
        )

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            torch.save(model.state_dict(), "models/best_model.pth")

    torch.save(model.state_dict(), "models/final_model.pth")

    with open("outputs/training_history.json", "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    plot_training_history(history, save_path="outputs/accuracy_loss_graph.png")

    print("Training complete.")
    print("Best model saved to models/best_model.pth")
    print("Training graph saved to outputs/accuracy_loss_graph.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a CNN on MNIST.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Adam learning rate.")
    args = parser.parse_args()

    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
