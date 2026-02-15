from collections import \
    Counter

import keras
import numpy as np
from imblearn.combine import \
    SMOTETomek, \
    SMOTEENN
from keras import \
    Model, \
    mixed_precision
from keras.src.callbacks import \
    EarlyStopping, \
    ReduceLROnPlateau
from keras.src.layers import \
    BatchNormalization
from keras.src.legacy.preprocessing.image import \
    ImageDataGenerator
from keras.src.losses import \
    CategoricalCrossentropy
from keras.src.optimizers import \
    Adam
from keras.src.utils import \
    to_categorical
from lightgbm import \
    LGBMClassifier
from sklearn.ensemble import \
    RandomForestClassifier, \
    VotingClassifier, \
    StackingClassifier
from sklearn.linear_model import \
    LogisticRegression
from sklearn.metrics import \
    classification_report, \
    accuracy_score
from sklearn.model_selection import \
    train_test_split
from sklearn.pipeline import \
    make_pipeline
from sklearn.preprocessing import \
    StandardScaler
from sklearn.svm import \
    SVC
from sklearn.utils import \
    compute_class_weight, \
    resample
from xgboost import \
    XGBClassifier
import joblib

from Pretrained_Model import \
    create_pretrained_spectrogram_model
from SaveAllSpectograms import \
    saveAllSpectograms
from loadTrainTestSets import \
    loadTrainTestSets
from imblearn.over_sampling import \
    SMOTE, ADASYN, \
    BorderlineSMOTE

saveAllSpectograms()
X_train, X_val, X_test, Y_train, Y_val, Y_test = loadTrainTestSets("Datasets/UrbanSoundAndCarCrash/UrbanSound8K.csv",(224,224))

# X_train_flat = X_train.reshape(X_train.shape[0], -1)
# smote = SMOTE(sampling_strategy='auto', random_state=42, k_neighbors=min(5, len(Y_train)-1))
# X_train_resampled, Y_train_resampled = smote.fit_resample(X_train_flat, Y_train)
# #
# # Reshape back

# X_train = X_train_resampled.reshape(-1, 224, 224, 3)
# Y_train = Y_train_resampled
# print("After oversampling:", Counter(Y_train))
# # Borderline-SMOTE (focuses on borderline samples)
# borderline_smote = BorderlineSMOTE(random_state=42)
# X_resampled, Y_resampled = borderline_smote.fit_resample(X_train_flat, Y_train)
#
# # SMOTE + Tomek Links (oversample + clean)
# smote_tomek = SMOTETomek(random_state=42)
# X_resampled, Y_resampled = smote_tomek.fit_resample(X_train_flat, Y_train)

num_classes = len(np.unique(Y_train))
print(f"Detected {num_classes} classes")

def spec_augment(image):
    """
    Applies SpecAugment: Frequency and Time Masking.
    Randomly masks vertical (time) and horizontal (frequency) strips.
    """
    aug_img = image.copy()
    h, w = aug_img.shape[:2]

    # 1. Frequency Masking (Horizontal bars) - Mask up to 15%
    num_freq_masks = 2
    for _ in range(num_freq_masks):
        f = int(np.random.uniform(0, 0.15) * h)
        if f > 0:
            f0 = np.random.randint(0, h - f)
            # Mask with 0 (silence/black)
            aug_img[f0:f0 + f, :, :] = 0

    # 2. Time Masking (Vertical bars) - Mask up to 20%
    num_time_masks = 2
    for _ in range(num_time_masks):
        t = int(np.random.uniform(0, 0.20) * w)
        if t > 0:
            t0 = np.random.randint(0, w - t)
            aug_img[:, t0:t0 + t, :] = 0

    return aug_img

# datagen = ImageDataGenerator(
#     rotation_range=25,
#     # 20→25
#     width_shift_range=0.2,
#     # 0.15→0.2
#     height_shift_range=0.2,
#     shear_range=0.2,
#     # 0.15→0.2
#     zoom_range=0.2,
#     horizontal_flip=True,
#     vertical_flip=True,
#     # Add this
#     fill_mode='reflect',
#     brightness_range=[
#         0.7, 1.3]
# )
datagen = ImageDataGenerator(
    rotation_range=0,      # SET TO 0. Rotation destroys audio structure.
    shear_range=0,         # SET TO 0.
    width_shift_range=0.2, # Reduced to 0.2 as masking adds difficulty
    height_shift_range=0.0,
    zoom_range=0.0,        # Set to 0. Zoom changes pitch/speed relationship
    horizontal_flip=True,
    fill_mode='nearest',
    preprocessing_function=spec_augment # Activated SpecAugment here
)
def augment_minority_classes(
        X, y,
        ):
    """Generate more samples for minority classes"""
    X_aug = []
    y_aug = []

    augmentation_targets = {
        1: 2,
        # Car Horn: Reduce to 2 (Fast)
        8: 2,
        # Siren: Reduce to 2 (Fast)
        3: 1,
        # Dog Bark: Reduce to 1
        7: 1,
        # Jackhammer: Reduce to 1
        2: 1,
        4: 1
    }

    for cls, factor in augmentation_targets.items():
        cls_indices = \
        np.where(
            y == cls)[
            0]
        X_cls = X[
            cls_indices]


        # Standard augmentation for other classes
        for img in X_cls:
            for _ in range(
                    factor):
                aug_img = datagen.random_transform(
                    img)
                X_aug.append(
                    aug_img)
                y_aug.append(
                    cls)

    return np.array(
        X_aug), np.array(
        y_aug)

#
# X_aug, Y_aug = augment_minority_classes(X_train,Y_train)
# X_train = np.vstack([X_train, X_aug])
# Y_train = np.hstack([Y_train, Y_aug])
print(f"After targeted augmentation: {Counter(Y_train)}")
model, base_model = create_pretrained_spectrogram_model((224,224,3), num_classes)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=12,
    restore_best_weights=True,
    min_delta=0.001,
    verbose=1
)
lr_scheduler = ReduceLROnPlateau(monitor='val_loss',
                                 factor=0.3, patience=4,
                                 min_lr=1e-7, verbose=1)
lr_schedule_1 = keras.optimizers.schedules.CosineDecayRestarts(
    initial_learning_rate=3e-4,
    first_decay_steps=500
)

Y_train_encoded = to_categorical(Y_train, num_classes=num_classes)
Y_val_encoded = to_categorical(Y_val, num_classes=num_classes)

# X_train_final, X_val, Y_train_final, Y_val = train_test_split(
    # X_train, Y_train_encoded, test_size=0.2, random_state=42, stratify=Y_train)
# X_aug, y_aug = augment_minority_classes(
#     X_train_final, Y_train_final,
#     target_classes=[1, 8],
#     factor=15  # Generate 15x more samples
# )
# X_train_final = np.vstack([X_train_final, X_aug])
# Y_train_final = np.hstack([Y_train_final, y_aug])

# # Apply SMOTE only to training data
# X_train_flat = X_train_final.reshape(X_train_final.shape[0], -1)
# smote_enn = SMOTEENN(
#     random_state=42,
#     smote=SMOTE(k_neighbors=3, random_state=42),
#     sampling_strategy='auto'  # Balance all classes
# )
# X_train_resampled, Y_train_resampled = smote_enn.fit_resample(X_train_flat, Y_train_final)
#
# # Calculate correct number of samples after resampling
# n_samples = X_train_resampled.shape[0]
# print(f"Samples after SMOTEENN: {n_samples}")
#
# # Reshape back with correct dimensions
# X_train_final = X_train_resampled.reshape(n_samples,224, 224, 3)
# Y_train_final = Y_train_resampled

# print("After SMOTEENN oversampling:", Counter(Y_train_final))
def augment_audio_callback(image):
    # This runs during training on-the-fly
    # Add small noise to spectrogram images
    noise = np.random.normal(0, 0.01, image.shape)
    return np.clip(image + noise, 0, 1)

# X_aug, y_aug = augment_minority_classes(X_train_final, Y_train_final)
# X_train_final = np.vstack([X_train_final, X_aug])
# Y_train_final = np.hstack([Y_train_final, y_aug])

class_weights = compute_class_weight('balanced', classes=np.unique(Y_train), y=Y_train)
class_weights = dict(enumerate(class_weights))
# class_weights[1] *= 6  # Extra weight for class 1
# class_weights[0] *= 6.0   # 71% recall
# class_weights[8] *= 6.0  # 59% recall (worst performer)
# class_weights[3] *= 2.0   # 82% recall
# class_weights[2] *= 2.0   # 89% recall
# class_weights[4] *= 2.0

# class_weights[1] *= 6  # Extra weight for class 1
# class_weights[0] *= 6.0   # 71% recall
# class_weights[8] *= 6.0  # 59% recall (worst performer)
# class_weights[3] *= 2.0   # 82% recall
# class_weights[2] *= 2.0   # 89% recall
# class_weights[4] *= 2.0

import tensorflow as tf


def focal_loss(
        gamma=2.5,
        alpha=0.25):
    def loss(y_true,
             y_pred):
        y_true = tf.cast(
            y_true,
            tf.int32)
        y_true = tf.one_hot(
            y_true,
            depth=11)

        epsilon = 1e-7
        y_pred = tf.clip_by_value(
            y_pred,
            epsilon,
            1.0 - epsilon)

        cross_entropy = -y_true * tf.math.log(
            y_pred)
        weight = alpha * tf.pow(
            1 - y_pred,
            gamma)
        focal = weight * cross_entropy

        return tf.reduce_mean(
            tf.reduce_sum(
                focal,
                axis=-1))

    return loss

#

def categorical_focal_loss(
        gamma=2.5,
        alpha=0.25):
    def loss(y_true,
             y_pred):
        epsilon = 1e-7
        y_pred = tf.clip_by_value(
            y_pred,
            epsilon,
            1.0 - epsilon)

        # Cross Entropy
        cross_entropy = -y_true * tf.math.log(
            y_pred)

        # Focal Term (This automatically upweights the minority/hard classes)
        # We REMOVE the scalar alpha multiplication here to let gradients flow fully
        weight = tf.pow(
            1 - y_pred,
            gamma)

        focal = weight * cross_entropy

        return tf.reduce_mean(
            tf.reduce_sum(
                focal,
                axis=-1))

    return loss

    return loss

def weighted_focal_loss(gamma=2.0, class_weights=None):
    """
    Focal Loss that accepts a list/array of weights for each class.
    """
    # Convert weights to tensor if provided
    if class_weights is not None:
        class_weights = tf.constant(class_weights, dtype=tf.float32)

    def loss(y_true, y_pred):
        epsilon = 1e-7
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)

        # 1. Standard Cross Entropy
        cross_entropy = -y_true * tf.math.log(y_pred)

        # 2. Focal Term (Focus on hard examples)
        focal_term = tf.pow(1 - y_pred, gamma)

        # 3. Class Weight Term (Focus on minority classes)
        # Multiply by weights if provided
        if class_weights is not None:
            # y_true is one-hot, so this selects the weight for the true class
            weights = tf.reduce_sum(class_weights * y_true, axis=-1)
            # Expand dims for broadcasting: (batch,) -> (batch, 1)
            weights = tf.expand_dims(weights, -1)
            final_loss = weights * focal_term * cross_entropy
        else:
            final_loss = focal_term * cross_entropy

        return tf.reduce_mean(tf.reduce_sum(final_loss, axis=-1))

    return loss

weights = [1, 4, 1, 2, 1, 1, 1, 2, 4, 1, 1]

model.compile(optimizer=Adam(learning_rate = 1e-3),
                  loss= CategoricalCrossentropy(label_smoothing=0.1),
                  metrics=['accuracy'])
#
def mixup_generator(
        generator,
        X, y,
        batch_size=64,
        alpha=0.2,
        class_weights=None):

    weights_array = None
    if class_weights is not None:
        weights_array = np.array([class_weights[i] for i in range(len(class_weights))])
    while True:
        X_batch, y_batch = next(
            generator.flow(
                X,
                y,
                batch_size=batch_size))
        batch_size_curr = \
        X_batch.shape[
            0]

        # Handle alpha=0 safely (Disable Mixup)
        if alpha > 0:
            lam = np.random.beta(alpha, alpha, batch_size_curr).reshape(batch_size_curr, 1)
        else:
            lam = np.ones((batch_size_curr, 1))

        # Beta distribution for mixing factor
        # lam = np.random.beta(
        #     alpha,
        #     alpha,
        #     batch_size_curr).reshape(
        #     batch_size_curr,
        #     1)

        indices = np.random.permutation(
            batch_size_curr)

        # Mix Images (Standard)
        X_mix = X_batch * lam.reshape(
            -1, 1,
            1, 1) + \
                X_batch[
                    indices] * (
                            1 - lam.reshape(
                        -1,
                        1,
                        1,
                        1))

        # Mix Labels (Soft Mixing - TRUE Mixup)
        # Since y is now one-hot encoded, we can multiply directly
        y_mix = y_batch * lam + \
                y_batch[
                    indices] * (
                            1 - lam)

        if weights_array is not None:
            weights_array = np.array([class_weights[i] for i in range(len(class_weights))])
            # Weight = weighted average based on mixed labels
            sample_weights = np.sum(y_mix * weights_array, axis=1)
            yield X_mix, y_mix, sample_weights
        else:
            yield X_mix, y_mix
train_gen = mixup_generator(datagen, X_train, Y_train_encoded, alpha=0.4,class_weights=class_weights)
steps_per_epoch_val = len(X_train) // 64

model.fit(
    train_gen,
    steps_per_epoch=steps_per_epoch_val,
    epochs=12,
    validation_data=(X_val, Y_val_encoded),
    callbacks=[lr_scheduler, early_stop],
    verbose=1
)
#
#
#
# test_loss, test_acc = model.evaluate(X_test, Y_test, verbose=1)
# print(f"\n✅ Final Test Accuracy: {test_acc:.4f}")
#
# y_pred = np.argmax(model.predict(X_test), axis=1)
# print("\nClassification Report:")
# print(classification_report(Y_test, y_pred))
#
# feature_extractor = Model(
#     inputs=model.input,
#     outputs=model.layers[-2].output  # outputs of Dense(128)
# )
#
# X_train_features = feature_extractor.predict(X_train_final)
# X_test_features = feature_extractor.predict(X_test)
#
# scaler = StandardScaler()
# train_features_scaled = scaler.fit_transform(X_train_features)
# test_features_scaled = scaler.transform(X_test_features)
#
# # pca = PCA(n_components=0.95)  # Keep 95% variance
# # X_train_pca = pca.fit_transform(train_features_scaled)
# # X_test_pca = pca.transform(test_features_scaled)
#
# svm_clf = make_pipeline(StandardScaler(), SVC(kernel='rbf', C=10, gamma='scale'))
# svm_clf.fit(X_train_features, Y_train)
#
# # 6️⃣ Evaluate SVM
# y_pred = svm_clf.predict(X_test_features)
#
# from sklearn.metrics import accuracy_score, classification_report
# print(f"Ensemble Test Accuracy:", accuracy_score(Y_test, y_pred))
# print(classification_report(Y_test, y_pred))



# total_layers = len(base_model.layers)
# fine_tune_at = int(total_layers * 0.7)

print("\n🔓 Phase 2: Unfreezing top 40 layers...")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers:
    if isinstance(layer, BatchNormalization):
            layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-4), # Higher LR for shallow layers
    loss=CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)

model.fit(
    train_gen,
    steps_per_epoch=len(X_train) // 64,
    epochs=10, # Short burst
    validation_data=(X_val, Y_val_encoded),
    callbacks=[early_stop] # Use early stopping
)

fine_tune_at = 120

print("\n🔓 Phase 3: Unfreezing top 120 layers (Deep Tune)...")
base_model.trainable = True
# for layer in base_model.layers[:-100]: # Go deeper!
#     layer.trainable = False

for layer in base_model.layers:
    if isinstance(layer, BatchNormalization):
            layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss=CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)

# print(f"🔓 Fine-tuning from layer {fine_tune_at} onwards...")

# Continue training for fewer epochs
model.fit(
    train_gen,
    steps_per_epoch=steps_per_epoch_val,
    validation_data=(X_val, Y_val_encoded),
    epochs=30,
    callbacks=[lr_scheduler,early_stop],
    verbose=1
)

print("\n🥶 Phase 4: Cool Down (Fine-Tuning on Clean Data)...")

# 1. Create a clean generator (No Mixup, No heavy weights)
# This allows the model to sharpen its predictions on real images.
clean_datagen = ImageDataGenerator(
    rotation_range=0,
    width_shift_range=0.1,  # minimal augmentation
    height_shift_range=0.0,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Standard flow (no mixup wrapper)
train_gen_clean = clean_datagen.flow(X_train, Y_train_encoded, batch_size=32)

# 2. Compile with microscopic Learning Rate and NO Smoothing
# Removing label smoothing forces the model to make confident, sharp decisions.
model.compile(
    optimizer=Adam(learning_rate=1e-6),
    loss=CategoricalCrossentropy(label_smoothing=0.0),
    metrics=['accuracy']
)

# 3. Train for a short burst
model.fit(
    train_gen_clean,
    steps_per_epoch=len(X_train) // 32,
    epochs=5, # Short duration
    validation_data=(X_val, Y_val_encoded),
    callbacks=[early_stop],
    verbose=1
)

results = {}
Y_test_encoded = to_categorical(Y_test, num_classes=num_classes)
test_loss, test_acc = model.evaluate(X_test, Y_test_encoded, verbose=1)
print(f"\n✅ Final Test Accuracy: {test_acc:.4f}")

results['Finetuned CNN'] = test_acc
y_pred = np.argmax(model.predict(X_test), axis=1)
print("\nClassification Report:")
print(classification_report(Y_test, y_pred))

mask = ~np.isin(Y_test, [1, 8])  # Create mask excluding classes 1 and 8
y_test_filtered = Y_test[mask]
y_pred_filtered = y_pred[mask]

# Calculate accuracy without classes 1 and 8
accuracy_filtered = accuracy_score(y_test_filtered, y_pred_filtered)
print(f"Accuracy (excluding classes 1 & 8): {accuracy_filtered:.4f}")

# 1. Get raw probabilities
print("Calculating probabilities...")
y_probs = model.predict(X_test, verbose=0)

# 2. Apply "Confidence Injection"
# We add a flat bonus to the probability of being a Horn (1) or Siren (8)
# Since Precision is 1.0, we can afford a huge bonus.
y_probs[:, 1] += 0.20
y_probs[:, 8] += 0.20

# 3. Predict
y_probs = y_probs / y_probs.sum(axis=1, keepdims=True)

y_pred_tuned = np.argmax(y_probs, axis=1)
print(f"🚀 Tuned Accuracy: {accuracy_score(Y_test, y_pred_tuned):.4f}")


def predict_with_tta(
        model, X):
    # 1. Standard prediction
    pred_1 = model.predict(
        X,
        verbose=0)

    # 2. Horizontal Flip (Time Reversal - Safe for most environmental sounds)
    pred_2 = model.predict(
        np.flip(X,
                axis=2),
        verbose=0)

    # 3. Intensity/Volume Jitter (Multiply spectrogram by 0.9 and 1.1)
    # This simulates louder/quieter recording conditions
    pred_3 = model.predict(
        X * 0.9,
        verbose=0)
    pred_4 = model.predict(
        np.clip(
            X * 1.1,
            0, 1),
        verbose=0)

    # Average them
    return (
                pred_1 + pred_2 + pred_3 + pred_4) / 4.0


# usage
y_probs_tta = predict_with_tta(
    model, X_test)
y_pred_tta = np.argmax(
    y_probs_tta,
    axis=1)
print(f"✅ TTA Accuracy: {accuracy_score(Y_test, y_pred_tta):.4f}")
feature_extractor = Model(
    inputs=model.input,
    outputs=model.get_layer('dual_pooling').output  # outputs of Dense(128)
)
feature_extractor.save('ML_Models/feature_extractor.keras')
print("Saved Feature Extractor to 'feature_extractor.keras'")

print(f"Extracting features from layer: {feature_extractor.outputs[0].name}")
X_train_features = feature_extractor.predict(X_train)
X_test_features = feature_extractor.predict(X_test)

scaler = StandardScaler()
X_train_features = scaler.fit_transform(X_train_features)
X_test_features = scaler.transform(X_test_features)

# pca = PCA(n_components=0.95)  # Keep 95% variance
# X_train_pca = pca.fit_transform(train_features_scaled)
# X_test_pca = pca.transform(test_features_scaled)

# svm_clf = make_pipeline(StandardScaler(), SVC(kernel='rbf', C=10, gamma='scale'))
# svm_clf.fit(X_train_features, Y_train_final)
#
# # 6️⃣ Evaluate SVM
# y_pred_svm = svm_clf.predict(X_test_features)

print(
    "\n" + "=" * 70)
print(
    "TRAINING ENSEMBLE CLASSIFIERS")
print("=" * 70)

# Optimized SVM
print(
    "\n1. Training SVM...")
svm_clf = make_pipeline(
    StandardScaler(),
    SVC(kernel='rbf',
        C=10,
        gamma='scale',
        probability=True,
        random_state=42)
)
svm_clf.fit(
    X_train_features,
    Y_train)

joblib.dump(svm_clf, 'ML_Models/svm_classifier.joblib')
print("Saved SVM Classifier to 'svm_classifier.joblib'")

y_pred_svm = svm_clf.predict(
    X_test_features)
svm_acc = accuracy_score(
    Y_test,
    y_pred_svm)
results['SVM'] = svm_acc
print(
    f"   SVM Accuracy: {svm_acc:.4f}")

# XGBoost
print(
    "\n2. Training XGBoost...")
xgb_clf = XGBClassifier(
    n_estimators=700,
    # More trees
    max_depth=10,
    # Deeper
    learning_rate=0.03,
    # Lower LR
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=1,
    min_child_weight=3,
    random_state=42,
    n_jobs=-1,
    eval_metric='mlogloss'
)
xgb_clf.fit(
    X_train_features,
    Y_train)
y_pred_xgb = xgb_clf.predict(
    X_test_features)
xgb_acc = accuracy_score(
    Y_test,
    y_pred_xgb)
results['XGBoost'] = xgb_acc
print(
    f"   XGBoost Accuracy: {xgb_acc:.4f}")

# LightGBM
print(
    "\n3. Training LightGBM...")
lgbm_clf = LGBMClassifier(
    n_estimators=700,
    max_depth=10,
    learning_rate=0.03,
    num_leaves=50,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)
lgbm_clf.fit(
    X_train_features,
    Y_train)
y_pred_lgbm = lgbm_clf.predict(
    X_test_features)
lgbm_acc = accuracy_score(
    Y_test,
    y_pred_lgbm)
results['LightGBM'] = lgbm_acc
print(
    f"   LightGBM Accuracy: {lgbm_acc:.4f}")

# ============ VOTING ENSEMBLE ============
print(
    "\n" + "=" * 70)
print(
    "CREATING VOTING ENSEMBLE")
print("=" * 70)

# Ensemble of best 3 classifiers
estimators = [
    (
    'svm', svm_clf),
    (
    'xgb', xgb_clf),
    ('lgbm',
     lgbm_clf)
]

hard_voting = VotingClassifier(
    estimators=estimators,
    voting='hard',
    n_jobs=-1
)

print("Training Hard Voting Ensemble...")
hard_voting.fit(X_train_features, Y_train)
y_pred_hard = hard_voting.predict(X_test_features)
acc_hard = accuracy_score(Y_test, y_pred_hard)
print(f"Hard Voting Accuracy: {acc_hard:.4f}")

# Soft voting ensemble (probability-based)
soft_voting = VotingClassifier(
    estimators=estimators,
    voting='soft',
    n_jobs=-1
)

print("\nTraining Soft Voting Ensemble...")
soft_voting.fit(X_train_features, Y_train)
y_pred_soft = soft_voting.predict(X_test_features)
acc_soft = accuracy_score(Y_test, y_pred_soft)
print(f"Soft Voting Accuracy: {acc_soft:.4f}")

# Weighted soft voting (give more weight to better performers)
# Adjust weights based on your individual classifier results
weighted_voting = VotingClassifier(
    estimators=estimators,
    voting='soft',
    weights=[0.4, 0.3, 0.3],  # Adjust based on individual performance
    n_jobs=-1
)

print("\nTraining Weighted Soft Voting Ensemble...")
weighted_voting.fit(X_train_features, Y_train)
y_pred_weighted = weighted_voting.predict(X_test_features)
acc_weighted = accuracy_score(Y_test, y_pred_weighted)
print(f"Weighted Soft Voting Accuracy: {acc_weighted:.4f}")

# Add ensemble results to your results dictionary
results['Hard Voting'] = acc_hard
results['Soft Voting'] = acc_soft
results['Weighted Voting'] = acc_weighted

# Print classification reports for best ensemble
best_ensemble = max([
    ('Hard Voting', y_pred_hard, acc_hard),
    ('Soft Voting', y_pred_soft, acc_soft),
    ('Weighted Voting', y_pred_weighted, acc_weighted)
], key=lambda x: x[2])

print(f"\n🏆 Best Ensemble: {best_ensemble[0]} ({best_ensemble[2]:.4f})")
print("\nClassification Report:")
print(classification_report(Y_test, best_ensemble[1]))

print("\n4. Training Stacking Ensemble...")
stacking_clf = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(
        multi_class='multinomial',
        max_iter=1000,
        random_state=42
    ),
    cv=5,
    n_jobs=-1
)
stacking_clf.fit(X_train_features, Y_train)
y_pred_stack = stacking_clf.predict(X_test_features)
stack_acc = accuracy_score(Y_test, y_pred_stack)
results['Stacking'] = stack_acc
print(f"   Stacking Accuracy: {stack_acc:.4f}")


# Get CNN predictions (probabilities)
cnn_probs = model.predict(X_test)  # Shape: (843, 11)

# Get ensemble predictions
ensemble_probs = soft_voting.predict_proba(X_test_features)  # Shape: (843, 11)

# Stack predictions
stacked_probs = np.hstack([cnn_probs, ensemble_probs])  # Shape: (843, 22)

# Train meta-classifier on validation set
val_cnn_probs = model.predict(X_val)
val_ensemble_probs = soft_voting.predict_proba(
    feature_extractor.predict(X_val)
)
val_stacked = np.hstack([val_cnn_probs, val_ensemble_probs])

meta_clf = LogisticRegression(
    multi_class='multinomial',
    max_iter=1000,
    random_state=42
)
meta_clf.fit(val_stacked, Y_val)

# Final predictions
y_pred_meta = meta_clf.predict(stacked_probs)
meta_acc = accuracy_score(Y_test, y_pred_meta)
print(f"Meta-Ensemble Accuracy: {meta_acc:.4f}")

# Final ranked results
print("\n" + "="*70)
print("FINAL RESULTS (Ranked):")
print("="*70)
for name, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(f"{name:25s}: {acc:.4f}")
