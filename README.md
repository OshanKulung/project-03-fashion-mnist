# Fashion MNIST Classification (Deep Learning)

## Overview
This project explores Computer Vision using PyTorch to classify 70,000 grayscale images of clothing into 10 categories (T-shirts, trousers, sneakers, etc.). 

The goal of this project was to understand the fundamentals of Deep Learning by building two different Neural Network architectures from scratch and comparing their performance.

## Tech Stack
- **Deep Learning Framework:** PyTorch, Torchvision
- **Data Manipulation:** NumPy, Pandas
- **Visualization:** Matplotlib
- **Environment:** Jupyter Notebooks

## The Dataset
The Fashion MNIST dataset is a drop-in replacement for the classic MNIST digits dataset. It contains 60,000 training images and 10,000 test images. Each image is 28x28 pixels and belongs to one of 10 classes.

## Models Built & Results

### 1. Multi-Layer Perceptron (MLP) - Baseline
- **Architecture:** Flattened the 28x28 images into a 1D array of 784 pixels, passed them through one hidden layer (128 neurons) with ReLU activation, and outputted 10 logits.
- **Result:** Achieved an **87.09%** accuracy on the test set.
- **Limitation:** Flattening the image destroys spatial relationships (the model doesn't know which pixels are next to each other).

### 2. Convolutional Neural Network (CNN) - Advanced
- **Architecture:** Utilized `Conv2d` layers to extract spatial features (edges, curves), `MaxPool2d` to downsample the images, and `Dropout` to prevent overfitting. 
- **Result:** Achieved a **91.59%** accuracy on the test set.
- **Why it won:** The CNN sliding window (kernel) preserves the spatial structure of the image, allowing the model to recognize actual visual patterns rather than just pixel values.

## Key Learnings
- Mastered PyTorch Tensors, `.view()` reshaping, and `DataLoader` batching.
- Built custom `nn.Module` architectures from scratch.
- Implemented the full PyTorch training loop (Forward pass, Loss calculation, Backward pass, Optimizer step).
- Learned how to save model weights (`state_dict`) and run inference on single images.

## Project Structure
- `notebooks/01_pytorch_basics.ipynb`: Introduction to Tensors, DataLoaders, and building the baseline MLP.
- `notebooks/02_cnn_model.ipynb`: Building, training, and evaluating the Convolutional Neural Network.
- `.gitignore`: Ensures large model weights (`.pth`) and the dataset are not pushed to GitHub.

## How to Run
1. Clone this repository.
2. Set up a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   pip install torch torchvision matplotlib jupyter