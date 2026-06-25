import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "rps_cnn_model.keras")

CLASS_NAMES = ["paper", "rock", "scissors"]


def predict_image(image_path):
    model = load_model(MODEL_PATH)

    img = image.load_img(image_path, target_size=(150, 150))
    img_array = image.img_to_array(img)

    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array, verbose=0)

    predicted_class = CLASS_NAMES[np.argmax(prediction)]
    confidence = np.max(prediction)

    print(f"Classe prevista : {predicted_class}")
    print(f"Confidenza      : {confidence:.2%}")


if __name__ == "__main__":

    image_path = input("Inserisci il percorso dell'immagine: ").strip()

    if os.path.exists(image_path):
        predict_image(image_path)
    else:
        print("File non trovato.")