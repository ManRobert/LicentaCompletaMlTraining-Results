import os
import cv2
import numpy as np


def load_alz_images(DATASET_PATH, IMAGE_SIZE):
    images, labels = [], []
    class_names = os.listdir(DATASET_PATH)
    for label_id, class_name in enumerate(class_names):
        class_path = os.path.join(DATASET_PATH, class_name)
        for file_name in os.listdir(class_path):
            img_path = os.path.join(class_path, file_name)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, IMAGE_SIZE)
                images.append(img)
                labels.append(label_id)
    return np.array(images), np.array(labels), class_names
