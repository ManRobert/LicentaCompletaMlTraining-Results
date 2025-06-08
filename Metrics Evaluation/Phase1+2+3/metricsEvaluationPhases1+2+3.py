import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import precision_score, recall_score, f1_score
from Utils.loadData import load_alz_images

IMAGE_SIZE = (128, 128)

DATASET_PATH = "C:/Users/robi_/Desktop/kaggle_set_1/Combined Dataset/test"

X_test, y_test, class_names = load_alz_images(DATASET_PATH, IMAGE_SIZE)
X_test = X_test / 255.0

# phase1
custom_model = load_model(
    r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase1\custom_model.h5")
resnet_model = load_model(
    r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase1\resnet_model.h5")
custom_modelv2 = load_model(
    r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase1\custom_modelv2.h5")
resnet_modelv2 = load_model(
    r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase1\resnet_modelv2.h5")

# phase2
custom_model_augumentat = load_model(
    r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase2\custom_model_augumented.h5")
resnet_model_augumentat = load_model(
    r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase2\resnet_model_augmented.h5")

# phase3
soft_voting_esemble_model = load_model(
    r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase3\soft_voting_ensemble_model.h5")
# phase 3 extra test
soft_voting_esemble_modelv2 = load_model(
    r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase3\soft_voting_ensemble_modelv2.h5")

models = {
    "Custom model v1": custom_model,
    "ResNet50 v1": resnet_model,
    "Custom model v2": custom_modelv2,
    "ResNet50 v2": resnet_modelv2,
    "Custom model v1 Augumented": custom_model_augumentat,
    "ResNet50 model v1 Augumented": resnet_model_augumentat,
    "Hybrid model": soft_voting_esemble_model,
    "Hybrid model v2": soft_voting_esemble_modelv2
}

for name, model in models.items():
    y_pred = np.argmax(model.predict(X_test), axis=1)

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

    precision = precision_score(y_test, y_pred, average='macro')
    recall = recall_score(y_test, y_pred, average='macro')
    f1 = f1_score(y_test, y_pred, average='macro')

    print(f"{name} - Test Accuracy: {accuracy * 100:.2f}%")
    print(f"Precizia: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
