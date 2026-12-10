
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix


def evaluate_model(model, x_test, y_test, class_names):
    os.makedirs("results", exist_ok=True)

    # Evaluate model
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=1)

    print("\nTest Loss:", test_loss)
    print("Test Accuracy:", test_accuracy)

    # Make predictions
    predictions = model.predict(x_test)
    predicted_classes = predictions.argmax(axis=1)

    # Classification report
    report = classification_report(
        y_test,
        predicted_classes,
        target_names=class_names
    )

    print("\nClassification Report:")
    print(report)

    # Save classification report
    with open("results/classification_report.txt", "w") as file:
        file.write(f"Test Loss: {test_loss}\n")
        file.write(f"Test Accuracy: {test_accuracy}\n\n")
        file.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_test, predicted_classes)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title("CNN Confusion Matrix")
    plt.tight_layout()
    plt.savefig("results/confusion_matrix.png")
    plt.show()
