# CNN Image Classification

A CNN-based image classification project developed using Python and TensorFlow/Keras. The model uses the CIFAR-10 dataset to classify images into 10 different categories.

## 1. Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Scikit-learn
- Seaborn
- VS Code

## 2. Features

- CIFAR-10 dataset loading and preprocessing
- CNN architecture with 3 convolutional layers
- Data augmentation (flipping, rotation, and zoom)
- Model training with early stopping
- Training and validation accuracy/loss graphs
- Classification report (Precision, Recall, F1-score)
- Confusion matrix
- Prediction on new images
- Saving the trained model

## 3. Project Structure

```text
CNN-Image-Classification/
│
├── main.py
├── requirements.txt
├── README.md
│
├── src/
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
└── results/
```

## 4. Prerequisites

Before running the project, install:

- Python 3.10 or later
- Visual Studio Code
- Python extension for VS Code
- Git

## 5. Setup Instructions

### Step 1: Clone the Repository

Open your terminal and execute:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the Project in VS Code

Navigate to the project directory:

```bash
cd CNN-Image-Classification
```

Open the project in VS Code:

```bash
code .
```

### Step 3: Create a Virtual Environment

Open the VS Code terminal:

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 5: Select Python Interpreter

In VS Code:

1. Press `Ctrl + Shift + P`.
2. Search for `Python: Select Interpreter`.
3. Select the Python interpreter from your `venv` environment.

### Step 6: Install Dependencies

Run:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Run the Project

Make sure your terminal is in the project root directory.

Execute:

```bash
python main.py
```

The program automatically performs the following operations:

1. Downloads and loads the CIFAR-10 dataset.
2. Preprocesses training, validation, and testing data.
3. Builds the CNN model.
4. Trains the model for up to 15 epochs.
5. Applies early stopping based on validation loss.
6. Saves the trained model.
7. Displays training accuracy and loss graphs.
8. Evaluates the model using test data.
9. Generates a classification report and confusion matrix.

## 7. Image Prediction

After successfully training the model, it is saved in:

```text
models/cnn_model.keras
```

To predict a new image, create a Python file in the project root directory named `test_prediction.py`.

Add the following code:

```python
import tensorflow as tf
from src.predict import predict_image

model = tf.keras.models.load_model("models/cnn_model.keras")

predict_image(model, "test_image.jpg")
```

Place your test image in the project root directory and replace `test_image.jpg` with its filename.

Run:

```bash
python test_prediction.py
```

The model will display the predicted class and confidence.

## 8. Output Files

After running the project, the following files are generated:

 File  Description 
------
 `models/cnn_model.keras` - Trained CNN model 
 `training_accuracy.png` - Training and validation accuracy graph 
 `training_loss.png` - Training and validation loss graph 
 `results/classification_report.txt` - Precision, recall, and F1-score 
 `results/confusion_matrix.png` - Confusion matrix visualization 

## 9. Dataset Information

This project uses the CIFAR-10 dataset.

- Total images: 60,000
- Image dimensions: 32 × 32 pixels
- Image type: RGB
- Number of classes: 10

The dataset is automatically downloaded using TensorFlow Keras during the first execution.

## 10. Notes

- The first execution may take longer because the dataset needs to be downloaded and the model needs to be trained.
- Training time depends on your system hardware.
- A GPU is recommended for faster training but is not mandatory.
- Run all commands from the project root directory.

## 11. Author

CNN Image Classification Project
Anupam Yadav