# Neural Network Digit Recognizer - Interactive Visualizer

An interactive educational tool that lets you draw digits and watch a neural network recognize them in real-time. Built with TensorFlow and Pygame, this project visualizes how neural networks process handwritten digits through their layers.

![Neural Network Visualization](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 🎯 Features

- **Interactive Drawing Canvas**: Draw digits 0-9 with your mouse
- **Real-time Prediction**: See the neural network's prediction instantly
- **Network Visualization**: Watch neuron activations flow through the network layers
- **Educational**: Perfect for learning how neural networks work
- **MNIST Dataset**: Trained on 60,000 handwritten digit examples

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- 500 MB free disk space (for dependencies and model)

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/Handwriting-Recog-NN-Viz.git
cd Handwriting-Recog-NN-Viz
```

### 2. Set Up the Environment

#### Automatic Setup (Recommended)

Run the setup script - it handles everything automatically:

```bash
python setup.py
```

#### Manual Setup (Alternative)

If the automatic setup doesn't work, follow these steps:

**Create Virtual Environment:**

```bash
# Windows
python -m venv venv

# macOS/Linux
python3 -m venv venv
```

**Activate Virtual Environment:**

```bash
# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

**Install Dependencies:**

```bash
pip install -r requirements.txt
```

**Note for Mac Users (Apple Silicon M1/M2/M3):**

If you have an Apple Silicon Mac, you may want to use the optimized TensorFlow version:

```bash
pip install tensorflow-macos tensorflow-metal
```

### 3. Train the Model

Train the neural network on the MNIST dataset (~2-5 minutes):

```bash
python train_model.py
```

This will:
- Download the MNIST dataset (if not already cached)
- Train a neural network with 2 hidden layers (16 neurons each)
- Save the trained model as `mnist_model.keras`
- Generate a training history plot (`training_history.png`)
- Achieve ~94% accuracy on test data

### 4. Run the Visualizer

Launch the interactive visualizer:

```bash
python visualizer.py
```

## 🎮 How to Use

1. **Draw a Digit**: Click and drag in the black canvas to draw a digit (0-9)
2. **Predict**: Click the blue "Predict" button to see the network's prediction
3. **Watch**: Observe how activations flow through the network layers
4. **Clear**: Click the red "Clear" button to start over
5. **Exit**: Press ESC or close the window to quit

### Tips for Best Results

- Draw digits **large** and **centered** in the canvas
- Use **thick strokes** (the brush is already sized appropriately)
- Try to match the style of handwritten digits (not printed fonts)
- If predictions are wrong, try redrawing more clearly

## 🏗️ Project Structure

```
Handwriting-Recog-NN-Viz/
├── setup.py              # Automated setup script
├── train_model.py        # Trains the neural network
├── visualizer.py         # Interactive visualization tool
├── requirements.txt      # Python dependencies
├── README.md            # This file
├── .gitignore           # Git ignore rules
├── mnist_model.keras    # Trained model (generated)
└── training_history.png # Training metrics (generated)
```

## 🧠 Neural Network Architecture

```
Input Layer:    784 neurons (28×28 pixel image, flattened)
                    ↓
Hidden Layer 1: 16 neurons (ReLU activation)
                    ↓
Hidden Layer 2: 16 neurons (ReLU activation)
                    ↓
Output Layer:   10 neurons (Softmax activation)
                (probabilities for digits 0-9)
```

## 📦 Dependencies

- **numpy**: Numerical computations
- **tensorflow**: Machine learning framework
- **matplotlib**: Training visualization plots
- **pygame**: Interactive drawing interface
- **pillow**: Image processing

## 🔧 Troubleshooting

### Virtual Environment Issues

**Problem**: `venv\Scripts\activate` not found (Windows)
```bash
# Try this instead:
venv\Scripts\activate.bat
```

**Problem**: Permission denied (macOS/Linux)
```bash
# Make the activate script executable:
chmod +x venv/bin/activate
source venv/bin/activate
```

### TensorFlow Installation Issues

**Problem**: TensorFlow won't install on Apple Silicon Mac
```bash
# Use the Apple-optimized version:
pip install tensorflow-macos tensorflow-metal
```

**Problem**: Import error after installation
```bash
# Make sure you're in the virtual environment:
# You should see (venv) at the start of your terminal prompt

# If not, activate it:
source venv/bin/activate  # macOS/Linux
venv\Scripts\activate     # Windows
```

### Model Not Found Error

**Problem**: `Error: Could not load 'mnist_model.keras'`
```bash
# You need to train the model first:
python train_model.py
```

### Pygame/Display Issues

**Problem**: Pygame window doesn't appear (Linux)
```bash
# Install SDL dependencies:
sudo apt-get install python3-dev libsdl2-dev libsdl2-image-dev libsdl2-mixer-dev libsdl2-ttf-dev
```

**Problem**: Pygame window appears blank (macOS)
```bash
# Try updating pygame:
pip install --upgrade pygame
```

### Poor Prediction Accuracy

- Make sure you're drawing **white on black** (the canvas should be black)
- Draw digits **larger** and more centered
- Use smooth, continuous strokes
- Try digits that are more clearly written
- Retrain the model if it was interrupted: `python train_model.py`

## 🎓 Educational Use

This project is perfect for:

- **Computer Science Students**: Learning neural networks and deep learning
- **Teachers**: Demonstrating how AI recognizes patterns
- **Workshops**: Hands-on machine learning introduction
- **Self-Study**: Understanding neural network visualization

### Learning Objectives

- Understand neural network architecture (layers, neurons, activations)
- See how images are preprocessed for machine learning
- Visualize forward propagation through a network
- Learn about the MNIST dataset
- Gain hands-on experience with TensorFlow and Pygame

## 🤝 Contributing

Contributions are welcome! Feel free to:

- Report bugs
- Suggest new features
- Improve documentation
- Submit pull requests

## 📄 License

This project is licensed under the MIT License - feel free to use it for educational purposes.

## 🙏 Acknowledgments

- **MNIST Dataset**: Yann LeCun, Corinna Cortes, and Christopher Burges
- **TensorFlow**: Google Brain Team
- **Pygame**: The Pygame Community

## 📧 Contact

If you have questions or run into issues:

1. Check the troubleshooting section above
2. Review the error message carefully
3. Make sure you've followed all setup steps
4. Open an issue on GitHub with details about your problem

---

**Happy Learning! 🚀**

Draw some digits and watch the neural network magic happen!