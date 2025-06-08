# import numpy as np
# import pickle
# from sklearn.model_selection import train_test_split
# from tensorflow.keras.models import load_model
# from tensorflow.keras.models import Model
# from xgboost import XGBClassifier
# from tensorflow.keras.applications.resnet50 import preprocess_input
# from Utils.loadData import load_alz_images
#
# IMAGE_SIZE = (128, 128)
# DATASET_PATH = "C:/Users/robi_/Desktop/kaggle_set_1/Combined Dataset/train"
#
# images, labels, class_names = load_alz_images(DATASET_PATH, IMAGE_SIZE)
# images = preprocess_input(images.astype(np.float32))
#
# X_train, X_test, y_train, y_test = train_test_split(
#     images, labels, test_size=0.2, random_state=42, stratify=labels
# )
#
# resnet_model = load_model(
#     r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase1\resnet_model.h5")
#
# feature_model = Model(inputs=resnet_model.input, outputs=resnet_model.get_layer('global_average_pooling2d').output)
# X_train_features = feature_model.predict(X_train, verbose=1).reshape(len(X_train), -1)
# X_test_features = feature_model.predict(X_test, verbose=1).reshape(len(X_test), -1)
#
# xgb_model = XGBClassifier(
#     objective='multi:softmax',
#     num_class=len(class_names),
#     eval_metric='mlogloss',
#     n_estimators=100
# )
# xgb_model.fit(X_train_features, y_train)
#
# with open(r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase4\xgb_stacking_model.pkl",
#           "wb") as f:
#     pickle.dump(xgb_model, f)

# v2

import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model
from tensorflow.keras.models import Model
from xgboost import XGBClassifier
from tensorflow.keras.applications.resnet50 import preprocess_input
from Utils.loadData import load_alz_images

IMAGE_SIZE = (128, 128)
DATASET_PATH = "C:/Users/robi_/Desktop/kaggle_set_1/Combined Dataset/train"

images, labels, class_names = load_alz_images(DATASET_PATH, IMAGE_SIZE)
images = preprocess_input(images.astype(np.float32))

X_train, X_test, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, random_state=42, stratify=labels
)

resnet_model = load_model(
    r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase1\resnet_model.h5")

feature_model = Model(
    inputs=resnet_model.input,
    outputs=resnet_model.get_layer('global_average_pooling2d').output
)

X_train_features = feature_model.predict(X_train, verbose=1).reshape(len(X_train), -1)
X_test_features = feature_model.predict(X_test, verbose=1).reshape(len(X_test), -1)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_features)
X_test_scaled = scaler.transform(X_test_features)

xgb_model = XGBClassifier(
    objective='multi:softmax',
    num_class=len(class_names),
    eval_metric='mlogloss',
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

xgb_model.fit(
    X_train_scaled, y_train,
    eval_set=[(X_test_scaled, y_test)],
    verbose=True
)

with open(r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase4\xgb_stacking_model.pkl",
          "wb") as f:
    pickle.dump(xgb_model, f)

with open(r"C:\Users\robi_\PycharmProjects\licenta_antrenare_toate_fazele\Outputs\Phase4\scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

