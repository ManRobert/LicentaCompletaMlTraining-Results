# import joblib
# from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
# from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
# from Utils.loadData import load_alz_images
#
# IMAGE_SIZE = (128, 128)
# DATASET_PATH = "C:/Users/robi_/Desktop/kaggle_set_1/Combined Dataset/test"
# XGB_MODEL_PATH = r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase4\xgb_stacking_model.pkl"
#
# X_test, y_test, class_names = load_alz_images(DATASET_PATH, IMAGE_SIZE)
# X_test = X_test / 255.0
#
# feature_extractor = ResNet50(weights='imagenet', include_top=False, pooling='avg', input_shape=(128, 128, 3))
# X_test_features = feature_extractor.predict(preprocess_input(X_test))
#
# xgb_model = joblib.load(XGB_MODEL_PATH)
#
# y_pred = xgb_model.predict(X_test_features)
#
# accuracy = accuracy_score(y_test, y_pred)
# precision = precision_score(y_test, y_pred, average='macro')
# recall = recall_score(y_test, y_pred, average='macro')
# f1 = f1_score(y_test, y_pred, average='macro')
#
# print(f"Accuracy: {accuracy * 100:.2f}%")
# print(f"Precision: {precision:.4f}")
# print(f"Recall: {recall:.4f}")
# print(f"F1 Score: {f1:.4f}")

# v2

import joblib
import pickle
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from Utils.loadData import load_alz_images

IMAGE_SIZE = (128, 128)
DATASET_PATH = "C:/Users/robi_/Desktop/kaggle_set_1/Combined Dataset/test"
XGB_MODEL_PATH = r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase4\xgb_stacking_model.pkl"
SCALER_PATH = r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase4\scaler.pkl"

X_test, y_test, class_names = load_alz_images(DATASET_PATH, IMAGE_SIZE)
X_test = preprocess_input(X_test.astype('float32'))

feature_extractor = ResNet50(weights='imagenet', include_top=False, pooling='avg', input_shape=(128, 128, 3))
X_test_features = feature_extractor.predict(X_test)

with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

X_test_scaled = scaler.transform(X_test_features)

xgb_model = joblib.load(XGB_MODEL_PATH)

y_pred = xgb_model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
