from keras.models import Model
from keras.layers import Input,Conv2D, MaxPooling1D,MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from keras.src.layers import \
    GlobalAveragePooling2D
from keras.src.optimizers import \
    Adam
from keras.src.optimizers.schedules import \
    CosineDecayRestarts
from keras.src.regularizers import \
    regularizers

def create_functional_model(input_shape, num_classes):
    inputs = Input(shape=input_shape)

    x = Conv2D(8, (3, 3),activation='relu', padding='same', kernel_regularizer=regularizers.L2(0.001))(inputs)
    # x = BatchNormalization()(x)
    x = MaxPooling2D(2,2)(x)
    x = Dropout(
        0.3)(x)

    x = Conv2D(16, (3, 3),activation='relu',padding='same', kernel_regularizer=regularizers.L2(0.001))(x)
    x = BatchNormalization()(x)
    # x = MaxPooling2D(2, 2)(x)
    x = Dropout(0.3)(x)

    x = Conv2D(32, (3, 3),activation='relu',padding='same',kernel_regularizer=regularizers.L2(0.001))(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D(
        2, 2)(x)
    x = Dropout(
        0.3)(x)

    x = Conv2D(64, (3, 3),activation='relu',padding='same',kernel_regularizer=regularizers.L2(0.001))(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D(2, 2)(x)
    x = Dropout(0.3)(x)

    x = Conv2D(128, (3, 3),activation='relu',padding='same',kernel_regularizer=regularizers.L2(0.001))(x)
    x = BatchNormalization()(x)
    # x = MaxPooling2D(2, 2)(x)
    x = Dropout(0.3)(x)

    x = Conv2D(256, (3, 3),activation='relu',padding='same',kernel_regularizer=regularizers.L2(0.001))(x)
    # x = BatchNormalization()(x)
    x = GlobalAveragePooling2D()(x)

    # x = Dense(256,activation='relu',kernel_regularizer=regularizers.L2(0.001))(x)
    # x = Dropout(0.4)(x)

    x = Dense(512,activation='relu',kernel_regularizer=regularizers.L2(0.001))(x)
    features = Dropout(0.4)(x)

    outputs = Dense(num_classes, activation='softmax')(features)

    model = Model(inputs=inputs,outputs=outputs)
    lr_schedule = CosineDecayRestarts(
        initial_learning_rate=1e-4,
        first_decay_steps=1000
    )
    model.compile(optimizer=Adam(learning_rate = lr_schedule),loss='sparse_categorical_crossentropy',metrics=['accuracy'])

    feature_extractor = Model(
        inputs=inputs,
        outputs=features)

    model.summary()
    return model, feature_extractor