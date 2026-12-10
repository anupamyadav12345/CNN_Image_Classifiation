
import os
import sys

# Add src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from data_loader import load_dataset, CLASS_NAMES
from train import train_model, plot_training_history
from evaluate import evaluate_model


def main():

    print("Loading CIFAR-10 dataset...")

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_dataset()

    print("Dataset loaded successfully!")

    print("\nBuilding CNN model...")

    print("\nTraining CNN model...")

    model, history = train_model(
        x_train, y_train, x_val, y_val
    )

    plot_training_history(history)

    # Save trained model
    os.makedirs("models", exist_ok=True)
    model.save("models/cnn_model.keras")

    print("\nModel saved successfully!")

    print("\nEvaluating model...")

    evaluate_model(model, x_test, y_test, CLASS_NAMES)

    print("\nProject completed successfully!")


if __name__ == "__main__":
    main()
