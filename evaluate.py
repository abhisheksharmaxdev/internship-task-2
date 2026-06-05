"""
Evaluate the trained CNN model on the MNIST test set.

Run:
    python evaluate.py
"""

import argparse
import os
import subprocess
import sys


if sys.version_info >= (3, 13):
    print("Restarting with Python 3.12 for PyTorch compatibility...")
    completed_process = subprocess.run(["py", "-3.12", *sys.argv], check=False)
    sys.exit(completed_process.returncode)


import torch
from sklearn.metrics import classification_report, confusion_matrix

from data_loader import CLASS_NAMES, get_data_loaders
from model import CNNClassifier
from visualize import plot_confusion_matrix, plot_sample_predictions


def get_device():
    """Use GPU if available, otherwise use CPU."""

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_model(model_path="models/best_model.pth", batch_size=64):
    """Load a saved model and evaluate it on the MNIST test set."""

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Could not find {model_path}. Run python train.py before evaluation."
        )

    os.makedirs("outputs", exist_ok=True)

    device = get_device()
    print(f"Using device: {device}")

    _, _, test_loader = get_data_loaders(batch_size=batch_size)

    model = CNNClassifier(num_classes=10).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_labels = []
    all_predictions = []
    sample_images = []
    sample_labels = []
    sample_predictions = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

            if len(sample_images) < 12:
                remaining = 12 - len(sample_images)
                sample_images.extend(images[:remaining].cpu())
                sample_labels.extend(labels[:remaining].cpu().numpy())
                sample_predictions.extend(predicted[:remaining].cpu().numpy())

    correct = sum(
        predicted == actual for predicted, actual in zip(all_predictions, all_labels)
    )
    test_accuracy = correct / len(all_labels)

    print(f"Test Accuracy: {test_accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_predictions, target_names=CLASS_NAMES))

    matrix = confusion_matrix(all_labels, all_predictions)
    plot_confusion_matrix(
        matrix,
        class_names=CLASS_NAMES,
        save_path="outputs/confusion_matrix.png",
    )
    plot_sample_predictions(
        sample_images,
        sample_labels,
        sample_predictions,
        class_names=CLASS_NAMES,
        save_path="outputs/sample_predictions.png",
    )

    print("Confusion matrix saved to outputs/confusion_matrix.png")
    print("Sample predictions saved to outputs/sample_predictions.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained CNN on MNIST.")
    parser.add_argument(
        "--model-path",
        type=str,
        default="models/best_model.pth",
        help="Path to the saved .pth model file.",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    args = parser.parse_args()

    evaluate_model(model_path=args.model_path, batch_size=args.batch_size)
