
import tensorflow as tf
from tkinter import Tk, filedialog

from src.predict import predict_image

# Load trained model
model = tf.keras.models.load_model("models/cnn_model.keras")

# Open image selection window
root = Tk()
root.withdraw()

image_path = filedialog.askopenfilename(
    title="Select an Image",
    filetypes=[
        ("Image Files", "*.jpg *.jpeg *.png"),
        ("All Files", "*.*")
    ]
)

root.destroy()

if image_path:
    predict_image(model, image_path)
else:
    print("No image selected.")
