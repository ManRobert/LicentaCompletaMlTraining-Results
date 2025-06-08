import numpy as np
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tensorflow.keras.layers import Dropout
from Utils.loadData import load_alz_images
from Utils.printPlotAndSafe import chech_overfitting, safe_history

IMAGE_SIZE = (128, 128)

DATASET_PATH = "C:/Users/robi_/Desktop/kaggle_set_1/Combined Dataset/train"

X_train, y_train, class_names = load_alz_images(DATASET_PATH, IMAGE_SIZE)

X_train = X_train / 255.0

X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)


def pretrained_model(model, input_shape, num_classes):
    base_model = model(weights="imagenet", include_top=False, input_shape=input_shape)

    # urmatoarele 2 linii sunt in plus fata de varianta resnet50 v2
    for layer in base_model.layers:
        layer.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)

    # linia urmatoare in plus fata de resnet50 v1
    x = Dropout(0.5)(x)
    output = Dense(num_classes, activation="softmax")(x)
    model = Model(inputs=base_model.input, outputs=output)
    return model


resnet_model = pretrained_model(ResNet50, (IMAGE_SIZE[0], IMAGE_SIZE[1], 3), len(class_names))
resnet_model.compile(optimizer=Adam(learning_rate=0.0001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
history = resnet_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    # urmatoarea linie e diferita de resnet50 v1, in prima varianta au fost 10
    epochs=30,
    batch_size=32,
    callbacks=[early_stop]
)

chech_overfitting(history)  # in plus fata de v1

# resnet_model.save("resnet_model.h5")  # in plus de v1
# resnet_model.save("resnet_modelv2.h5")  # in plus de v1


# in plus fata de v1
safe_history(history, r"Outputs\Phase1\resnet_modelv2_history")

y_pred = np.argmax(resnet_model.predict(X_val), axis=1)

conf_matrix = confusion_matrix(y_val, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="magma", xticklabels=class_names, yticklabels=class_names)
plt.title("Matricea de confuzie")
plt.xlabel("Predictii")
plt.ylabel("Etichete")
plt.show()

# urmatorul grafic in plus fata de v1
plt.figure(figsize=(8, 6))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Evolutia pierderii (Loss)')
plt.xlabel('Epoca')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(r"Outputs\Phase1\resnet_modelv2_loss_plot.png")
plt.show()

# urmatorul grafic in plus fata de v1
plt.figure(figsize=(8, 6))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Evoluția acurateței')
plt.xlabel('Epoca')
plt.ylabel('Acuratete')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(r"Outputs\Phase1\resnet_modelv2_accuracy_plot.png")
plt.show()

conf_matrix_df = pd.DataFrame(conf_matrix, index=class_names, columns=class_names)
#conf_matrix_df.to_csv(r"Outputs\Phase1\confusion_matrix_resnet.csv")
