import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tensorflow.keras.callbacks import EarlyStopping
from Utils.loadData import load_alz_images
from Utils.printPlotAndSafe import chech_overfitting, safe_history

IMAGE_SIZE = (128, 128)
DATASET_PATH = "C:/Users/robi_/Desktop/kaggle_set_1/Combined Dataset/train"

images, labels, class_names = load_alz_images(DATASET_PATH, IMAGE_SIZE)
images = images / 255.0

X_train, X_val, y_train, y_val = train_test_split(images, labels, test_size=0.2, random_state=42)

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(256, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(class_names), activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
# urmatoarea linie e diferita de custom cnn v1, in prima varianta au fost 20
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=50, batch_size=32, callbacks=[early_stop])

chech_overfitting(history)  # in plus fata de v1

# model.save(r"Outputs\Phase1\custom_model.h5")
# model.save(r"Outputs\Phase1\custom_modelv2.h5")  # in plus fata de v1

y_pred = np.argmax(model.predict(X_val), axis=1)

# in plus fata de v1
safe_history(history, r"Outputs\Phase1\custom_modelv2_history")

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
plt.savefig(r"Outputs\Phase1\custom_modelv2_loss_plot.png")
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
plt.savefig(r"Outputs\Phase1\custom_modelv2_accuracy_plot.png")
plt.show()

conf_matrix_df = pd.DataFrame(conf_matrix, index=class_names, columns=np.unique(labels))
#conf_matrix_df.to_csv(r"Outputs\Phase1\confusion_matrix.csv")

