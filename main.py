from keras.src.callbacks import \
    EarlyStopping, \
    ReduceLROnPlateau
from keras.src.legacy.preprocessing.image import \
    ImageDataGenerator
from sklearn.decomposition import \
    PCA
from sklearn.metrics import \
    classification_report, \
    accuracy_score
from sklearn.model_selection import \
    KFold, \
    train_test_split, \
    GridSearchCV
from sklearn.neighbors import \
    KNeighborsClassifier
from sklearn.preprocessing import \
    StandardScaler
from sklearn.svm import \
    SVC
from sklearn.utils import \
    compute_class_weight
from keras.models import Model

from Functional_CNN_Model import \
    create_functional_model
from scipy.stats import mode
# from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
# import matplotlib
# matplotlib.use('TkAgg')
# import matplotlib.pyplot as plt


from loadTrainTestSets import loadTrainTestSets
import numpy as np
from CNN_Model import create_model

X_train, X_test, Y_train, Y_test = loadTrainTestSets("Datasets/UrbanSoundAndCarCrash/UrbanSound8K.csv", (100,100))

datagen = ImageDataGenerator(
    width_shift_range=0.05,
    # time shift (OK)
    height_shift_range=0.02,
    # small frequency jitter
    fill_mode='nearest'
)
datagen.fit(X_train)

num_classes = len(np.unique(Y_train))
print(num_classes)
model = create_model((100,100,3), num_classes)

X_train_final, X_val, Y_train_final, Y_val = train_test_split(
    X_train, Y_train, test_size=0.2, random_state=42, stratify=Y_train
)
train_gen = datagen.flow(X_train_final, Y_train_final, batch_size=128)
early_stop = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
# lr_sched = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
classes = np.unique(Y_train)
weights = compute_class_weight('balanced', classes=classes, y=Y_train)
class_weights = dict(zip(classes, weights))

model.fit(X_train_final,Y_train_final,
    validation_data=(X_val, Y_val),
    epochs=50,
    verbose=1,
    class_weight=class_weights)

test_loss, test_acc = model.evaluate(X_test, Y_test, verbose=1)
print(f"Final Test Accuracy (Fold 10): {test_acc:.4f}")

y_pred = np.argmax(model.predict(X_test), axis=1)
print(classification_report(Y_test, y_pred))
# y_pred_prob = model.predict(X_test)
#
# # Convert probabilities to class indices
# y_pred = np.argmax(y_pred_prob, axis=1)
# cm = confusion_matrix(Y_test, y_pred)
#
# # Display it nicely
# disp = ConfusionMatrixDisplay(confusion_matrix=cm)
# disp.plot(cmap=plt.cm.Blues, xticks_rotation='vertical')
# plt.title("Confusion Matrix")
# plt.show()

# Extract features (embeddings)
# train_features = feature_extractor.predict(X_train_final)
# test_features = feature_extractor.predict(X_test)

# print(f"Feature shape: {train_features.shape}")  # e.g., (n_samples, 128)
# scaler = StandardScaler()
# train_features_scaled = scaler.fit_transform(train_features)
# test_features_scaled = scaler.transform(test_features)
#
# pca = PCA(n_components=0.95)  # Keep 95% variance
# X_train_pca = pca.fit_transform(train_features_scaled)
# X_test_pca = pca.transform(test_features_scaled)
# #
# # param_grid = {
# #     'C': [i for i in range(10,30,2)],
# #     'gamma': [i for i in np.arange(0,1,0.1)],
# #     'kernel': ['rbf']
# # }
# #
# # # --- 3️⃣ Grid search ---
# # print("🔍 Tuning SVM hyperparameters...")
# # grid = GridSearchCV(
# #     SVC(),
# #     param_grid,
# #     cv=3,
# #     n_jobs=-1,
# #     verbose=2
# # )
# # grid.fit(train_features_scaled, Y_train_final)
# #
# # print(f"✅ Best parameters: {grid.best_params_}")
# #
# # # --- 4️⃣ Evaluate best model ---
# # best_svm = grid.best_estimator_
# # y_pred = best_svm.predict(test_features_scaled)
# #
# # print("\n🔹 Classification Report:")
# # print(classification_report(Y_test, y_pred, digits=3))
# # print("SVM Accuracy:", accuracy_score(Y_test, y_pred))
#
# n_estimators = 10  # number of KNN classifiers
# subspace_ratio = 0.6  # fraction of features used by each KNN
# n_features = X_train_pca.shape[1]
# knn_classifiers = []
# for i in range(
#         n_estimators):
#     # Randomly select a subset of feature indices
#     feature_indices = np.random.choice(n_features,int(n_features * subspace_ratio),replace=False)
#
#     knn = KNeighborsClassifier(n_neighbors=5)
#     knn.fit(X_train_pca[:,feature_indices],Y_train_final)
#
#     # Store the model and the indices it used
#     knn_classifiers.append((f"knn_{i}",knn,feature_indices))
#
# preds = []
# for name, knn, feature_indices in knn_classifiers:
#     p = knn.predict(X_test_pca[:, feature_indices])
#     preds.append(p)
#
# # Stack all predictions (shape = n_estimators x n_samples)
# preds = np.stack(preds, axis=0)
# # Majority vote along the ensemble dimension
# y_pred, _ = mode(preds, axis=0)
# y_pred = y_pred.flatten()
#
# from sklearn.metrics import accuracy_score, classification_report
# print(f"Ensemble Test Accuracy:", accuracy_score(Y_test, y_pred))
# print(classification_report(Y_test, y_pred))