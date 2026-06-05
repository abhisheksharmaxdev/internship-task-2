"""
Visualization helpers for training and evaluation results.
"""

import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import MNIST_MEAN, MNIST_STD


def plot_training_history(history, save_path="outputs/accuracy_loss_graph.png"):
    """Save training/validation loss and accuracy graphs in one image."""

    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], marker="o", label="Training Loss")
    plt.plot(epochs, history["validation_loss"], marker="o", label="Validation Loss")
    plt.title("Loss vs Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_accuracy"], marker="o", label="Training Accuracy")
    plt.plot(
        epochs,
        history["validation_accuracy"],
        marker="o",
        label="Validation Accuracy",
    )
    plt.title("Accuracy vs Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_confusion_matrix(matrix, class_names, save_path="outputs/confusion_matrix.png"):
    """Save a confusion matrix heatmap."""

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_sample_predictions(
    images,
    labels,
    predictions,
    class_names,
    save_path="outputs/sample_predictions.png",
):
    """Save sample test images with predicted and true labels."""

    plt.figure(figsize=(12, 6))
    mean = MNIST_MEAN[0]
    std = MNIST_STD[0]

    for index, image in enumerate(images):
        plt.subplot(3, 4, index + 1)
        image = image.squeeze().numpy()
        image = (image * std) + mean
        image = image.clip(0, 1)

        true_label = class_names[int(labels[index])]
        predicted_label = class_names[int(predictions[index])]
        color = "green" if true_label == predicted_label else "red"

        plt.imshow(image, cmap="gray")
        plt.title(f"Pred: {predicted_label}\nTrue: {true_label}", color=color)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
