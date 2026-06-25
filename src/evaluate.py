import os
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model

from data_pipeline import create_data_generators


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRAIN_DIR = os.path.join(BASE_DIR, "data", "rps")
TEST_DIR = os.path.join(BASE_DIR, "data", "rps-test-set")
MODEL_PATH = os.path.join(BASE_DIR, "models", "rps_cnn_model.keras")


def main():
    _, _, test_generator = create_data_generators(TRAIN_DIR, TEST_DIR)

    model = load_model(MODEL_PATH)

    predictions = model.predict(test_generator)
    predicted_classes = np.argmax(predictions, axis=1)

    true_classes = test_generator.classes
    class_names = list(test_generator.class_indices.keys())

    print("Matrice di confusione:")
    print(confusion_matrix(true_classes, predicted_classes))

    print("\nClassification report:")
    print(classification_report(true_classes, predicted_classes, target_names=class_names))


if __name__ == "__main__":
    main()