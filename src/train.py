import os
import matplotlib.pyplot as plt
from tensorflow.keras import callbacks, optimizers

from data_pipeline import create_data_generators
from model import build_cnn_model


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRAIN_DIR = os.path.join(BASE_DIR, "data", "rps")
TEST_DIR = os.path.join(BASE_DIR, "data", "rps-test-set")
MODEL_PATH = os.path.join(BASE_DIR, "models", "rps_cnn_model.keras")
PLOT_PATH = os.path.join(BASE_DIR, "outputs", "training_history.png")


class StopAtAccuracy(callbacks.Callback):
    def __init__(self, target_accuracy=0.98):
        super().__init__()
        self.target_accuracy = target_accuracy

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        accuracy = logs.get("accuracy")

        if accuracy is not None and accuracy >= self.target_accuracy:
            print(f"\nAccuratezza raggiunta: {accuracy:.2%}. Interrompo il training.")
            self.model.stop_training = True


def plot_training_history(history):
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]

    epochs = range(1, len(acc) + 1)

    plt.figure()
    plt.plot(epochs, acc, label="Training accuracy")
    plt.plot(epochs, val_acc, label="Validation accuracy")
    plt.plot(epochs, loss, label="Training loss")
    plt.plot(epochs, val_loss, label="Validation loss")
    plt.title("Andamento training CNN")
    plt.xlabel("Epoche")
    plt.ylabel("Valore")
    plt.legend()
    plt.savefig(PLOT_PATH)
    plt.close()


def main():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(PLOT_PATH), exist_ok=True)

    train_generator, validation_generator, test_generator = create_data_generators(
        TRAIN_DIR,
        TEST_DIR
    )

    print("Classi rilevate:", train_generator.class_indices)

    model = build_cnn_model()
    model.compile(
        optimizer=optimizers.RMSprop(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    history = model.fit(
        train_generator,
        epochs=20,
        validation_data=validation_generator,
        callbacks=[
            StopAtAccuracy(target_accuracy=0.98),
            callbacks.EarlyStopping(
                monitor="val_loss",
                patience=4,
                restore_best_weights=True
            )
        ]
    )

    test_loss, test_accuracy = model.evaluate(test_generator)

    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    model.save(MODEL_PATH)
    plot_training_history(history)

    print(f"Modello salvato in: {MODEL_PATH}")
    print(f"Grafico training salvato in: {PLOT_PATH}")


if __name__ == "__main__":
    main()