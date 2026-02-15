import keras
from keras import \
    Model
from keras.regularizers import \
    l2
from keras.src.applications.convnext import \
    ConvNeXtBase
from keras.src.applications.efficientnet_v2 import \
    EfficientNetV2B0, \
    EfficientNetV2M, \
    EfficientNetV2S
from keras.src.applications.inception_resnet_v2 import \
    InceptionResNetV2
from keras.src.applications.mobilenet_v3 import \
    MobileNetV3Large, \
    MobileNetV3Small
from keras.src.applications.resnet import \
    ResNet50
from keras.src.layers import \
    GlobalAveragePooling2D, \
    Dense, Dropout, \
    BatchNormalization, \
    GlobalMaxPooling2D, \
    Concatenate, \
    Add, Multiply, \
    MaxPooling2D
from tensorflow.keras.optimizers import \
    Adam


def create_pretrained_spectrogram_model(input_shape, num_classes):
    base_model = EfficientNetV2M(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    # total = len(
    #     base_model.layers)
    # # for layer in base_model.layers:
    # #     layer.trainable = False
    # #
    # # Freeze first 80% of layers
    # for layer in base_model.layers[
    #     :160]:
    #     layer.trainable = False
    #
    # x = base_model.output
    # x = GlobalAveragePooling2D(
    #     name='gap')(
    #     x)
    # x = BatchNormalization()(
    #     x)
    #
    # # Simplified head (fewer parameters = faster)
    # x = Dense(256,
    #           activation='relu',
    #           kernel_regularizer=l2(
    #               1e-3))(
    #     x)
    # x = Dropout(
    #     0.5)(x)
    # x = Dense(128,
    #           activation='relu', kernel_regularizer=l2(1e-3))(
    #     x)
    # x = Dropout(
    #     0.3)(x)


    # Freeze base model
    # for layer in base_model.layers:
    #     layer.trainable = False
    #
    # # base_model.trainable = False
    #
    # x = base_model.output
    # gap = GlobalAveragePooling2D(
    #     name='gap')(
    #     x)
    #
    # # Global Max Pooling - captures salient features
    # gmp = GlobalMaxPooling2D(
    #     name='gmp')(
    #     x)
    #
    # # Concatenate both pooling strategies
    # x = Concatenate(
    #     name='dual_pooling')(
    #     [gap, gmp])
    #
    # x = BatchNormalization(
    #     name='bn1')(
    #     x)
    # x = Dense(512,
    #           activation='relu',
    #           kernel_regularizer=l2(
    #               1e-5),
    #           name='dense1')(
    #     x)
    # x = Dropout(0.4,
    #             name='dropout1')(
    #     x)
    #
    # x = BatchNormalization(
    #     name='bn2')(
    #     x)
    # x = Dense(256,
    #           activation='relu',
    #           kernel_regularizer=l2(
    #               1e-5),
    #           name='dense2')(
    #     x)
    # x = Dropout(0.3,
    #             name='dropout2')(
    #     x)
    #
    # x = BatchNormalization(
    #     name='bn3')(
    #     x)
    # x = Dense(128,
    #           activation='relu',
    #           name='dense3')(
    #     x)
    # x = Dropout(0.2,
    #             name='dropout3')(
    #     x)






    # # ============ SQUEEZE-AND-EXCITATION ATTENTION ============
    # # Recalibrate feature importance
    # se_ratio = 16
    # se_shape = \
    # x.shape[-1]
    #
    # se = Dense(
    #     se_shape // se_ratio,
    #     activation='relu',
    #     name='se_squeeze')(
    #     x)
    # se = Dense(
    #     se_shape,
    #     activation='sigmoid',
    #     name='se_excite')(
    #     se)
    # x = Multiply(
    #     name='se_scale')(
    #     [x, se])
    #
    # # ============ CLASSIFICATION HEAD WITH RESIDUAL CONNECTION ============
    # x = BatchNormalization(
    #     name='bn1')(
    #     x)
    # x = Dropout(0.4,
    #             name='dropout1')(
    #     x)
    #
    # # First dense layer
    # x = Dense(256,
    #           activation='relu',
    #           kernel_regularizer=l2(
    #               1e-5),
    #           name='dense1')(
    #     x)
    # x = BatchNormalization(
    #     name='bn2')(
    #     x)
    # x = Dropout(0.3,
    #             name='dropout2')(
    #     x)
    #
    # # Second dense layer with residual connection
    # identity = Dense(
    #     128,
    #     name='residual_projection')(
    #     x)  # Project to 128 dims
    # x = Dense(128,
    #           activation='relu',
    #           name='dense2')(
    #     x)
    # x = Add(
    #     name='residual_add')(
    #     [x,
    #      identity])  # Skip connection
    #
    # x = BatchNormalization(
    #     name='bn3')(
    #     x)
    # x = Dropout(0.2,
    #             name='dropout3')(
    #     x)
    # x = GlobalAveragePooling2D()(x)
    #
    # x = Dropout(
    #     0.4)(x)
    # x = GlobalAveragePooling2D()(x)

    # x = base_model.output
    # x = GlobalAveragePooling2D()(
    #     x)
    # x = Dense(512, activation='relu',kernel_regularizer=l2(1e-4))(x)
    # x = Dropout(0.6)(x)
    # x = Dense(256,activation='relu',kernel_regularizer=l2(1e-4))(x)
    # x = Dropout(
    #     0.5)(x)



    # # BIGGER head
    # x = Dense(1024,
    #           activation='relu',
    #           kernel_regularizer=l2(
    #               1e-5))(
    #     x)  # 512→1024
    # x = Dropout(
    #     0.5)(x)
    # x = Dense(512,
    #           activation='relu',
    #           kernel_regularizer=l2(
    #               1e-5))(
    #     x)  # 256→512
    # x = Dropout(
    #     0.4)(x)wher
    # x = Dense(256,
    #           activation='relu')(
    #     x)  # Keep 256
    # x = Dropout(
    #     0.3)(x)
    base_model.trainable = False

    x = base_model.output
    avg_pool = GlobalAveragePooling2D(name='avg_pool')(x)
    max_pool = GlobalMaxPooling2D(name='max_pool')(x)
    x = Concatenate(name='dual_pooling')([avg_pool, max_pool])

    x = BatchNormalization()(x)
    x = Dense(512, activation='swish', kernel_regularizer=l2(1e-4))(x)
    x = Dropout(0.4)(x)
    x = Dense(256, activation='swish', kernel_regularizer=l2(1e-4))(x)
    x = Dropout(0.3)(x)
    # for layer in base_model.layers[
    #     :-50]:  # Freeze all but last 50 layers initially
    #     layer.trainable = False

    # x = base_model.output
    # avg_pool = GlobalAveragePooling2D(
    #     name='avg_pool')(
    #     x)
    #
    # # 2. Capture Max (Distinct Events like Sirens/Horns)
    # max_pool = GlobalMaxPooling2D(
    #     name='max_pool')(
    #     x)
    #
    # # 3. Combine them
    # x = Concatenate(
    #     name='dual_pooling')(
    #     [avg_pool,
    #      max_pool])
    # # 3. Add Stronger Regularization to the Head
    # x = BatchNormalization()(
    #     x)
    # x = Dense(512,
    #           kernel_regularizer=l2(
    #               1e-4))(
    #     x)
    # x = keras.layers.Activation(
    #     'swish')(
    #     x)  # Smoother than Leaky ReLU
    # x = Dropout(
    #     0.5)(x)
    #
    # x = Dense(256,
    #           kernel_regularizer=l2(
    #               1e-4))(
    #     x)
    # x = keras.layers.Activation(
    #     'swish')(x)
    # x = Dropout(
    #     0.4)(x)
    # output_bias = keras.initializers.Constant(
    #     -2.0)
    outputs = Dense(num_classes, activation='softmax')(x)
    lr_schedule = keras.optimizers.schedules.CosineDecayRestarts(
        initial_learning_rate=3e-4, first_decay_steps=1500
    )
    model = Model(inputs=base_model.input, outputs=outputs)
    # model.compile(optimizer=Adam(learning_rate = 1e-4),
    #               loss='sparse_categorical_crossentropy',
    #               metrics=['accuracy'])
    model.summary()
    return model, base_model
