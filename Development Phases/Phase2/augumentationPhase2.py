import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow.keras.models import load_model
import seaborn as sns
from sklearn.metrics import confusion_matrix

from Utils.printPlotAndSafe import chech_overfitting, safe_history

IMAGE_SIZE = (128, 128)
AUGMENTED_PATH = "C:/Users/robi_/Desktop/augumentate/train_images"
ORIGINAL_PATH = "C:/Users/robi_/Desktop/kaggle_set_1/Combined Dataset/train"


def load_alz_images(path):
    max_images_per_class = 3000
    images, labels = [], []
    class_names = os.listdir(path)
    for id, class_name in enumerate(class_names):
        class_path = os.path.join(path, class_name)
        file_names = os.listdir(class_path)
        file_names = np.random.choice(file_names, min(max_images_per_class, len(file_names)), replace=False)

        for file_name in file_names:
            img_path = os.path.join(class_path, file_name)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, IMAGE_SIZE)
                images.append(img)
                labels.append(id)
    return np.array(images), np.array(labels), class_names


def train_augmented_model(model_path, model_name, epochs):
    X_train, y_train, _ = load_alz_images(AUGMENTED_PATH)
    X_val, y_val, class_names = load_alz_images(ORIGINAL_PATH)

    X_train = X_train / 255.0
    X_val = X_val / 255.0

    model = load_model(model_path)
    if "resnet" in model_name.lower():
        for layer in model.layers[:100]:
            layer.trainable = False
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=epochs, batch_size=32)

    chech_overfitting(history)

    model.save(f"Outputs\\Phase2\\{model_name}_augmented.h5")

    y_pred = np.argmax(model.predict(X_val), axis=1)

    safe_history(f"Outputs\\Phase2\\{model_name}_augumented_history.pkl")

    conf_matrix = confusion_matrix(y_val, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="magma", xticklabels=class_names, yticklabels=class_names)
    plt.title("Matricea de confuzie")
    plt.xlabel("Predictii")
    plt.ylabel("Etichete")
    plt.savefig(f"Outputs\\Phase2\\{model_name}_augumented_confusion_matrix.png")
    plt.show()

    plt.figure(figsize=(8, 6))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Evolutia pierderii (Loss)')
    plt.xlabel('Epoca')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"Outputs\\Phase2\\{model_name}_augumented_loss_plot.png")
    plt.show()

    plt.figure(figsize=(8, 6))
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Evolutia acurateței')
    plt.xlabel('Epoca')
    plt.ylabel('Acuratete')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"Outputs\\Phase2\\{model_name}_augumented_accuracy_plot.png")
    plt.show()

    conf_matrix_df = pd.DataFrame(conf_matrix, index=class_names, columns=class_names)
    conf_matrix_df.to_csv(f"Outputs\\Phase2\\{model_name}_augumented_confusion_matrix.csv")


# train_augmented_model(r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase1\custom_model.h5",
#                       "custom_model", 20)
#
# train_augmented_model(r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase1\resnet_model.h5",
#                       "resnet_model", 10)
