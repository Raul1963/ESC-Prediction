import os

import pandas as pd
import numpy as np
from keras.src.applications.efficientnet_v2 import \
    preprocess_input

from keras.src.utils import \
    load_img, \
    img_to_array


def loadTrainTestSets(csvFilePath, shape):
    metadata = pd.read_csv(csvFilePath)

    train_meta = metadata[metadata['fold'] <= 8]
    val_meta = metadata[metadata['fold'] == 9]
    test_meta = metadata[metadata['fold'] == 10]


    train_files = [f"Datasets/ESC_MelSpectograms/fold{row['fold']}/{row['slice_file_name'].replace('.wav', '.png')}"
        for _, row in train_meta.iterrows()]
    val_files = [
        f"Datasets/ESC_MelSpectograms/fold{row['fold']}/{row['slice_file_name'].replace('.wav', '.png')}"
        for _, row in val_meta.iterrows()]
    test_files = [f"Datasets/ESC_MelSpectograms/fold{row['fold']}/{row['slice_file_name'].replace('.wav', '.png')}"
        for _, row in test_meta.iterrows()]

    Y_train = train_meta['classID'].values
    Y_val = val_meta['classID'].values
    Y_test = test_meta['classID'].values

    X_train = load_images(train_files, shape)
    X_val = load_images(val_files, shape)
    X_test = load_images(test_files, shape)

    num_classes = len(np.unique(Y_train))
    print(num_classes)
    # Y_train = to_categorical(Y_train, num_classes)
    # Y_test = to_categorical(Y_test, num_classes)
    # X_train, X_test, Y_train, Y_test
    return X_train, X_val, X_test, Y_train, Y_val, Y_test


def load_images(files, shape):
    data = []
    for f in files:
        if os.path.exists(f):
            img = load_img(f,target_size=shape)
            # img = img_to_array(img) / 255.0
            img = img_to_array(img)
            img = preprocess_input(img)
            data.append(img)
    return np.array(data)

# loadTrainTestSets("Datasets/UrbanSoundAndCarCrash/UrbanSound8K.csv")