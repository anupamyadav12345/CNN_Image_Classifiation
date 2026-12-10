
import numpy as np
import tensorflow as tf

from src.data_loader import CLASS_NAMES

def predict_image(model, image_path):
    image = tf.keras.utils.load_img(
        image_path,
        target_size=(32, 32)
    )

    image_array = tf.keras.utils.img_to_array(image)
    image_array = image_array / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array)

    predicted_index = np.argmax(predictions[0])
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = predictions[0][predicted_index] * 100

    print("Predicted Class:", predicted_class)
    print(f"Confidence: {confidence:.2f}%")

    return predicted_class
