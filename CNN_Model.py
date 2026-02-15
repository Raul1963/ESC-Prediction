from keras import \
    Input
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling1D,MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from keras.src.layers import \
    GlobalAveragePooling2D
from keras.src.optimizers import \
    Adam
from keras.src.optimizers.schedules import \
    CosineDecayRestarts
from keras.src.regularizers import \
    regularizers

from loadTrainTestSets import loadTrainTestSets


def create_model(input_shape, num_classes):
    model = Sequential()
    model.add(Input(input_shape))

    model.add(Conv2D(8, (3, 3),activation='relu', padding='same',
                     kernel_regularizer=regularizers.L2(0.0005)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(2, 2))

    model.add(Conv2D(16,(3,3), activation='relu', padding='same',
                     kernel_regularizer=regularizers.L2(0.0005)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(2,2))
    model.add(Dropout(0.3))

    model.add(Conv2D(32,(3,3), activation='relu', padding='same',
                     kernel_regularizer=regularizers.L2(0.0005)))
    model.add(BatchNormalization())

    model.add(Conv2D(64, (3, 3),activation='relu', padding='same',
                     kernel_regularizer=regularizers.L2(0.0005)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(2, 2))
    model.add(Dropout(0.3))

    model.add(Conv2D(128,(3,3),activation='relu', padding='same',
                     kernel_regularizer=regularizers.L2(0.0005)))
    model.add(BatchNormalization())
    model.add(GlobalAveragePooling2D())

    # model.add(Flatten())
    model.add(Dense(128,activation='relu',
                     kernel_regularizer=regularizers.L2(0.0005)))
    model.add(Dropout(0.4))

    model.add(
        Dense(256,
              activation='relu',
              kernel_regularizer=regularizers.L2(
                  0.0005)))
    model.add(
        Dropout(
            0.4))

    # model.add(Dense(256,activation='relu'))
    # model.add(Dropout(0.5))

    model.add(Dense(num_classes, activation='softmax'))

    lr_schedule = CosineDecayRestarts(
        initial_learning_rate=1e-4,
        first_decay_steps=1000
    )
    model.compile(optimizer=Adam(learning_rate = lr_schedule),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
    model.summary()
    return model

# create_model((128,128,3),11)