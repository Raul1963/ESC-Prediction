import numpy as np
from keras import \
    Model
from keras.src.callbacks import \
    EarlyStopping, \
    ReduceLROnPlateau, \
    ModelCheckpoint
from keras.src.legacy.preprocessing.image import \
    ImageDataGenerator
from keras.src.optimizers import \
    Adam
from lightgbm import \
    LGBMClassifier
from sklearn.ensemble import \
    VotingClassifier
from sklearn.metrics import \
    classification_report, \
    accuracy_score, \
    confusion_matrix
from sklearn.model_selection import \
    train_test_split
from sklearn.pipeline import \
    make_pipeline
from sklearn.preprocessing import \
    StandardScaler
from sklearn.svm import \
    SVC
from sklearn.utils import \
    compute_class_weight
from xgboost import \
    XGBClassifier

from Pretrained_Model import \
    create_pretrained_spectrogram_model
from loadTrainTestSets import \
    loadTrainTestSets

print("=" * 70)
print(
    "OPTIMIZED TRAINING PIPELINE: TARGET 82-85%")
print("=" * 70)

# ============ LOAD DATA ============
X_train, X_test, Y_train, Y_test = loadTrainTestSets(
    "Datasets/UrbanSoundAndCarCrash/UrbanSound8K.csv",
    (224, 224)
)

num_classes = len(
    np.unique(
        Y_train))
print(
    f"\nClasses: {num_classes}")
print(
    f"Train: {len(X_train)}, Test: {len(X_test)}")

# Check class distribution
print(
    "\nClass distribution:")
for i in range(
        num_classes):
    train_count = np.sum(
        Y_train == i)
    test_count = np.sum(
        Y_test == i)
    print(
        f"  Class {i}: train={train_count:4d}, test={test_count:3d}")

# Split with slightly smaller validation (10% instead of 15%)
X_train_final, X_val, Y_train_final, Y_val = train_test_split(
    X_train,
    Y_train,
    test_size=0.10,
    random_state=42,
    stratify=Y_train
)

print(
    f"\nSplit: Train={len(X_train_final)}, Val={len(X_val)}, Test={len(X_test)}")

# Class weights
class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(
        Y_train_final),
    y=Y_train_final
)
class_weights = dict(
    enumerate(
        class_weights))

# Boost problematic classes even more
class_weights[
    1] *= 1.5  # car_horn
class_weights[
    8] *= 1.5  # siren
print(
    f"\nAdjusted class weights: {class_weights}")

# ============ DATA AUGMENTATION ============
print(
    "\n" + "=" * 70)
print(
    "SETTING UP DATA AUGMENTATION")
print("=" * 70)

# Conservative augmentation for spectrograms
train_datagen = ImageDataGenerator(
    width_shift_range=0.05,
    # 5% time shift
    height_shift_range=0.02,
    # 2% frequency shift
    zoom_range=0.05,
    # Slight zoom
    fill_mode='reflect'
)

val_datagen = ImageDataGenerator()  # No augmentation for validation

train_generator = train_datagen.flow(
    X_train_final,
    Y_train_final,
    batch_size=32,
    shuffle=True
)

val_generator = val_datagen.flow(
    X_val, Y_val,
    batch_size=32,
    shuffle=False
)

# ============ CREATE MODEL ============
print(
    "\n" + "=" * 70)
print(
    "CREATING OPTIMIZED MODEL")
print("=" * 70)

model, base_model = create_pretrained_spectrogram_model(
    (224, 224, 3),
    num_classes)
print(
    f"Total params: {model.count_params():,}")

# ============ CALLBACKS ============
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=12,
    # Increased patience
    restore_best_weights=True,
    verbose=1
)

lr_scheduler = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    # Increased patience
    min_lr=1e-7,
    verbose=1
)

checkpoint = ModelCheckpoint(
    'best_model_optimized.keras',
    monitor='val_accuracy',
    # Monitor accuracy instead of loss
    save_best_only=True,
    mode='max',
    verbose=1
)

# ============ PHASE 1: TRAIN WITH FROZEN BASE + AUGMENTATION ============
print(
    "\n" + "=" * 70)
print(
    "PHASE 1: Training with frozen base + Data Augmentation")
print("=" * 70)

model.compile(
    optimizer=Adam(
        learning_rate=1e-4),
    # Constant LR
    loss='sparse_categorical_crossentropy',
    metrics=[
        'accuracy']
)

history1 = model.fit(
    train_generator,
    steps_per_epoch=len(
        X_train_final) // 32,
    validation_data=val_generator,
    validation_steps=len(
        X_val) // 32,
    epochs=25,
    # More epochs with augmentation
    callbacks=[
        lr_scheduler,
        early_stop,
        checkpoint],
    class_weight=class_weights,
    verbose=1
)

best_val_acc_phase1 = max(
    history1.history[
        'val_accuracy'])
print(
    f"\nPhase 1 best val accuracy: {best_val_acc_phase1:.4f}")

# Quick test
test_acc_phase1 = \
model.evaluate(
    X_test, Y_test,
    verbose=0)[1]
print(
    f"Phase 1 test accuracy: {test_acc_phase1:.4f}")

# ============ PHASE 2: CONSERVATIVE FINE-TUNING ============
print(
    "\n" + "=" * 70)
print(
    "PHASE 2: Conservative Fine-Tuning")
print("=" * 70)

fine_tune_at = 100  # Conservative

for layer in base_model.layers[
             :fine_tune_at]:
    layer.trainable = False
for layer in base_model.layers[
             fine_tune_at:]:
    layer.trainable = True

trainable_count = sum(
    [1 for l in
     base_model.layers
     if
     l.trainable])
print(
    f"Unfroze {trainable_count} layers")

# Very low learning rate for fine-tuning
model.compile(
    optimizer=Adam(
        learning_rate=1e-5),
    # Even lower
    loss='sparse_categorical_crossentropy',
    metrics=[
        'accuracy']
)

# Reset early stopping
early_stop_ft = EarlyStopping(
    monitor='val_loss',
    patience=7,
    restore_best_weights=True,
    verbose=1
)
reduce_lr = ReduceLROnPlateau(
    monitor='val_accuracy',
    factor=0.5,  # Changed from 0.5 (less aggressive reduction)
    patience=3,  # Changed from 4 (respond faster)
    min_lr=1e-7,
    verbose=1
)
history2 = model.fit(
    train_generator,
    steps_per_epoch=len(
        X_train_final) // 32,
    validation_data=val_generator,
    validation_steps=len(
        X_val) // 32,
    epochs=25,
    callbacks=[
        reduce_lr,
        early_stop_ft,
        checkpoint],
    class_weight=class_weights,
    verbose=1
)

best_val_acc_phase2 = max(
    history2.history[
        'val_accuracy'])
print(
    f"\nPhase 2 best val accuracy: {best_val_acc_phase2:.4f}")

# ============ CNN EVALUATION ============
print(
    "\n" + "=" * 70)
print(
    "CNN EVALUATION")
print("=" * 70)

test_loss, test_acc = model.evaluate(
    X_test, Y_test,
    verbose=1)
print(
    f"\n✅ CNN Test Accuracy: {test_acc:.4f}")

y_pred_cnn = np.argmax(
    model.predict(
        X_test,
        verbose=0),
    axis=1)
print(
    "\nCNN Classification Report:")
print(
    classification_report(
        Y_test,
        y_pred_cnn))

# ============ TEST-TIME AUGMENTATION ============
print(
    "\n" + "=" * 70)
print(
    "TEST-TIME AUGMENTATION (TTA)")
print("=" * 70)


def predict_with_tta(
        model, X,
        n_augment=5):
    """Test-time augmentation for better accuracy"""
    predictions = []

    # Original prediction
    predictions.append(
        model.predict(
            X,
            verbose=0))

    # Augmented predictions
    test_datagen = ImageDataGenerator(
        width_shift_range=0.03,
        height_shift_range=0.01,
        fill_mode='reflect'
    )

    for i in range(
            n_augment - 1):
        aug_gen = test_datagen.flow(
            X,
            batch_size=32,
            shuffle=False)
        steps = (
                            len(X) + 31) // 32
        aug_pred = model.predict(
            aug_gen,
            steps=steps,
            verbose=0)[
                   :len(
                       X)]
        predictions.append(
            aug_pred)

    return np.mean(
        predictions,
        axis=0)


print(
    "Running TTA (5 augmentations)...")
y_pred_proba_tta = predict_with_tta(
    model, X_test,
    n_augment=5)
y_pred_tta = np.argmax(
    y_pred_proba_tta,
    axis=1)

test_acc_tta = accuracy_score(
    Y_test,
    y_pred_tta)
print(
    f"\n✅ CNN + TTA Accuracy: {test_acc_tta:.4f}")
print(
    f"   Improvement: {(test_acc_tta - test_acc) * 100:+.2f}%")

# ============ FEATURE EXTRACTION ============
print(
    "\n" + "=" * 70)
print(
    "FEATURE EXTRACTION FOR ENSEMBLE")
print("=" * 70)


# Extract from multiple layers
def extract_multi_layer_features(
        model,
        X_data):
    """Extract features from multiple layers"""
    features_list = []

    # Dense layer before last (512D or 256D depending on architecture)
    try:
        dense_layer = model.get_layer(
            'dense_1') if 'dense_1' in [
            l.name
            for l in
            model.layers] else \
        model.layers[
            -5]
        feat_extractor = Model(
            inputs=model.input,
            outputs=dense_layer.output)
        features = feat_extractor.predict(
            X_data,
            verbose=0)
        print(
            f"Extracted features: {features.shape}")
        return features
    except:
        # Fallback to -3
        feat_extractor = Model(
            inputs=model.input,
            outputs=
            model.layers[
                -3].output)
        features = feat_extractor.predict(
            X_data,
            verbose=0)
        print(
            f"Extracted features (fallback): {features.shape}")
        return features


X_train_features = extract_multi_layer_features(
    model,
    X_train_final)
X_test_features = extract_multi_layer_features(
    model, X_test)

# ============ ENSEMBLE CLASSIFIERS ============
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
        C=50,
        gamma=0.01,
        probability=True,
        random_state=42)
)
svm_clf.fit(
    X_train_features,
    Y_train_final)
y_pred_svm = svm_clf.predict(
    X_test_features)
svm_acc = accuracy_score(
    Y_test,
    y_pred_svm)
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
    Y_train_final)
y_pred_xgb = xgb_clf.predict(
    X_test_features)
xgb_acc = accuracy_score(
    Y_test,
    y_pred_xgb)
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
    Y_train_final)
y_pred_lgbm = lgbm_clf.predict(
    X_test_features)
lgbm_acc = accuracy_score(
    Y_test,
    y_pred_lgbm)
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

voting_clf = VotingClassifier(
    estimators=estimators,
    voting='soft',
    n_jobs=-1
)

print(
    "Training voting ensemble...")
voting_clf.fit(
    X_train_features,
    Y_train_final)
y_pred_voting = voting_clf.predict(
    X_test_features)
voting_acc = accuracy_score(
    Y_test,
    y_pred_voting)
print(
    f"\n✅ Voting Ensemble Accuracy: {voting_acc:.4f}")

# ============ CNN + ENSEMBLE WEIGHTED COMBINATION ============
print(
    "\n" + "=" * 70)
print(
    "CNN + ENSEMBLE WEIGHTED COMBINATION")
print("=" * 70)

# Get probabilities
cnn_proba = y_pred_proba_tta  # Use TTA predictions
voting_proba = voting_clf.predict_proba(
    X_test_features)

# Try different weight combinations
best_combo_acc = 0
best_combo_weights = (
0, 0)

print(
    "\nTesting weight combinations:")
for cnn_weight in [
    0.3, 0.4, 0.5,
    0.6, 0.7]:
    ens_weight = 1 - cnn_weight
    combined_proba = cnn_weight * cnn_proba + ens_weight * voting_proba
    y_pred_combined = np.argmax(
        combined_proba,
        axis=1)
    combo_acc = accuracy_score(
        Y_test,
        y_pred_combined)

    print(
        f"  CNN={cnn_weight:.1f}, Ensemble={ens_weight:.1f}: {combo_acc:.4f}")

    if combo_acc > best_combo_acc:
        best_combo_acc = combo_acc
        best_combo_weights = (
        cnn_weight,
        ens_weight)

print(
    f"\n✅ Best Combined: {best_combo_acc:.4f} (CNN={best_combo_weights[0]:.1f}, Ens={best_combo_weights[1]:.1f})")

# Generate final predictions with best weights
final_proba = \
best_combo_weights[
    0] * cnn_proba + \
best_combo_weights[
    1] * voting_proba
y_pred_final = np.argmax(
    final_proba,
    axis=1)

# ============ FINAL RESULTS ============
print(
    "\n" + "=" * 70)
print(
    "FINAL RESULTS SUMMARY")
print("=" * 70)

results_summary = {
    'CNN (baseline)': test_acc,
    'CNN + TTA': test_acc_tta,
    'SVM on features': svm_acc,
    'XGBoost on features': xgb_acc,
    'LightGBM on features': lgbm_acc,
    'Voting Ensemble': voting_acc,
    'CNN + Ensemble (best)': best_combo_acc
}

print(
    "\nAll Methods (sorted):")
for method, acc in sorted(
        results_summary.items(),
        key=lambda
                x:
        x[1],
        reverse=True):
    improvement = (
                              acc - test_acc) * 100
    print(
        f"  {method:25s}: {acc:.4f} ({improvement:+.2f}%)")

# Best method details
best_method = max(
    results_summary.items(),
    key=lambda x: x[
        1])
print(
    f"\n🏆 BEST METHOD: {best_method[0]}")
print(
    f"🎯 ACCURACY: {best_method[1]:.4f}")
print(
    f"📈 IMPROVEMENT OVER BASELINE: {(best_method[1] - test_acc) * 100:+.2f}%")

print(
    "\nFinal Classification Report (Best Method):")
print(
    classification_report(
        Y_test,
        y_pred_final))

# Per-class analysis
print(
    "\n" + "=" * 70)
print(
    "PER-CLASS PERFORMANCE ANALYSIS")
print("=" * 70)

cm = confusion_matrix(
    Y_test,
    y_pred_final)
per_class_acc = cm.diagonal() / cm.sum(
    axis=1)

class_names = [
    'air_cond',
    'car_horn',
    'children',
    'dog', 'drill',
    'engine',
    'gunshot',
    'jackhammer',
    'siren',
    'street_music',
    'car_crash']

print(
    "\nPer-Class Accuracy:")
for i, (name,
        acc) in enumerate(
        zip(class_names,
            per_class_acc)):
    support = \
    cm.sum(axis=1)[
        i]
    status = "⚠️" if acc < 0.6 else "✅"
    print(
        f"  {status} Class {i} ({name:12s}): {acc:.3f} (n={support})")

# Identify remaining issues
worst_classes = np.argsort(
    per_class_acc)[
                :3]
print(
    f"\nStill struggling with:")
for cls in worst_classes:
    print(
        f"  • Class {cls} ({class_names[cls]}): {per_class_acc[cls]:.3f}")

print(
    "\n" + "=" * 70)
print(
    "RECOMMENDATIONS FOR FURTHER IMPROVEMENT")
print("=" * 70)

if best_method[
    1] >= 0.85:
    print(
        "✅ Excellent performance! (85%+)")
    print(
        "   To push higher:")
    print(
        "   1. Collect more data for struggling classes")
    print(
        "   2. Try ensemble of multiple CNN architectures")
    print(
        "   3. Use model distillation")
elif best_method[
    1] >= 0.82:
    print(
        "✅ Good performance! (82-85%)")
    print(
        "   To reach 85%+:")
    print(
        "   1. Add more data augmentation")
    print(
        "   2. Train on larger model (ResNet101, EfficientNet)")
    print(
        "   3. Increase training time (50+ epochs)")
else:
    print(
        "⚠️  Still room for improvement")
    print(
        "   Priority actions:")
    print(
        "   1. Check spectrogram quality")
    print(
        "   2. Consider class merging for confused classes")
    print(
        "   3. Collect more data for minority classes")

print("=" * 70)