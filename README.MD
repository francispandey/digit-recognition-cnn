# Handwritten Digit Recognition

Draw a digit from 0 to 9 and a convolutional neural network (CNN) predicts which one it is. The model is built with PyTorch and trained on the MNIST dataset. The drawing interface uses pygame.

## Features

- Draw and erase on a grid with the mouse
- Live prediction with a probability for each digit
- Preview of the 28×28 image the model receives
- Training data augmentation (small rotations, shifts and scaling)


## Setup

Requires Python 3.10 to 3.14.

```bash
python -m venv venv
```

Activate the environment:

```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

Install the packages:

```bash
python -m pip install -r requirements.txt
```

## Usage

Train the model. This downloads MNIST on the first run and saves `mnist_cnn.pth`:

```bash
python train.py
```

Start the drawing app:

```bash
python draw.py
```

| Control | Action |
|---|---|
| Left mouse button | Draw |
| Right mouse button | Erase |
| C or Clear button | Clear the grid |
| Esc | Quit |

## Project structure

```
├── model.py           CNN architecture
├── train.py           Training and evaluation
├── draw.py            Drawing interface and preprocessing
├── requirements.txt   Python packages
└── mnist_cnn.pth      Trained weights (created by train.py)
```

## How prediction works

1. The drawing is cropped to the digit.
2. It is resized to fit a 20×20 box and placed in a 28×28 image.
3. It is shifted so its centre of mass is in the middle, as in MNIST.
4. It is normalized and passed to the CNN.
5. Softmax turns the 10 output scores into probabilities.

## Limitations

The model learns only from MNIST, so unusual handwriting styles may be misread. It always picks a digit, even if the drawing isn't one.