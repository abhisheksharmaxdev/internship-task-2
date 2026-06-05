# MNIST Image Classification using PyTorch

## Objective

This project is a complete beginner-friendly deep learning project for image classification. It trains a Convolutional Neural Network (CNN) using PyTorch to recognize handwritten digits from the MNIST dataset. Each image is a small grayscale picture of a digit from 0 to 9, and the model learns to classify each image into the correct digit class.

The project follows a full machine learning workflow: loading a public dataset, splitting training data into training and validation sets, building a CNN from scratch, training the model, saving the best model, evaluating on test data, and generating visual results. The code is split into small files so each part of the project is easy to understand.

## Dataset Used

The project uses the MNIST dataset from `torchvision.datasets`. MNIST contains 60,000 training images and 10,000 test images. Every image has a size of 28 x 28 pixels and belongs to one of 10 classes. The dataset downloads automatically into the `data` folder the first time the scripts are run, so no manual dataset setup is needed.

## Model Architecture

The model is written from scratch using `torch.nn.Module`. It contains two convolution blocks followed by fully connected layers:

- Convolution layer with 32 filters, ReLU activation, and MaxPooling
- Convolution layer with 64 filters, ReLU activation, and MaxPooling
- Flatten layer
- Fully connected layer with 128 neurons
- ReLU activation and Dropout
- Final fully connected layer with 10 output logits

The model returns raw logits. This is correct for `CrossEntropyLoss` because PyTorch applies the needed softmax calculation internally during training.

## How to Run

Open this folder in VS Code:

```bash
code .
```

Use the VS Code terminal from this project folder. This PC has Python 3.14 as the default `python`, but PyTorch is working correctly on Python 3.12. The scripts automatically restart with Python 3.12 when needed.

Install the required libraries directly on the computer:

```bash
py -3.12 -m pip install -r requirements.txt
```

Train the model:

```bash
python train.py
```

Evaluate the trained model:

```bash
python evaluate.py
```

Optional custom training command:

```bash
python train.py --epochs 10 --batch-size 64 --learning-rate 0.001
```

## Results Summary

After training, the best validation model is saved as `models/best_model.pth`, and the final model is saved as `models/final_model.pth`. MNIST is a clean beginner dataset, so this CNN usually reaches strong accuracy after a few epochs. With the default 5 epochs, the test accuracy should normally be high, often around 98 percent or better depending on the machine and random training behavior.

The evaluation script prints the test accuracy and a classification report in the terminal. It also saves visualizations inside the `outputs` folder. Correct sample predictions are displayed in green, and incorrect predictions are displayed in red.

## Output Files

- `outputs/accuracy_loss_graph.png`: training and validation loss/accuracy curves
- `outputs/confusion_matrix.png`: confusion matrix heatmap for test predictions
- `outputs/sample_predictions.png`: sample test images with predicted and true labels
- `outputs/training_history.json`: saved loss and accuracy values for every epoch

## Libraries Used

This project uses PyTorch, TorchVision, Matplotlib, Seaborn, Scikit-learn, and NumPy. The code is intentionally simple, modular, and commented so beginners can follow the purpose of each file and understand the complete image classification pipeline.
