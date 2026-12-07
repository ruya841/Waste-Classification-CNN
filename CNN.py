from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_auc_score
)
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping

# Dataset source:
# https://www.kaggle.com/datasets/sujaykapadnis/cnn-waste-classification-image-dataset

# ============================================
# STEP 1: LOAD DATASET
# ============================================

dataset_path = "waste"
categories = ["organic", "recyclable"]

image_paths = []
labels = []

for category in categories:

    folder_path = os.path.join(dataset_path, category, category)

    for image in os.listdir(folder_path):

        image_path = os.path.join(folder_path, image)

        if os.path.isfile(image_path):
            image_paths.append(image_path)
            labels.append(category)

print("Total images:", len(image_paths))

# ============================================
# STEP 2: SPLIT DATASET
# 80% Training, 10% Validation, 10% Testing
# ============================================

X_train, X_temp, y_train, y_temp = train_test_split(
    image_paths,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

print("Training images:", len(X_train))
print("Validation images:", len(X_val))
print("Testing images:", len(X_test))

# ============================================
# STEP 3: CREATE DATAFRAMES
# ============================================

train_df = pd.DataFrame({
    'filename': X_train,
    'class': y_train
})

val_df = pd.DataFrame({
    'filename': X_val,
    'class': y_val
})

test_df = pd.DataFrame({
    'filename': X_test,
    'class': y_test
})

# ============================================
# STEP 4: IMAGE PREPROCESSING
# ============================================

train_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_dataframe(
    dataframe=train_df,
    x_col='filename',
    y_col='class',
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary',
    classes=categories,
    shuffle=True
)

val_data = test_datagen.flow_from_dataframe(
    dataframe=val_df,
    x_col='filename',
    y_col='class',
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary',
    classes=categories,
    shuffle=False
)

test_data = test_datagen.flow_from_dataframe(
    dataframe=test_df,
    x_col='filename',
    y_col='class',
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary',
    classes=categories,
    shuffle=False
)

# ============================================
# STEP 5: BUILD CNN MODEL
# ============================================

model = models.Sequential([

    layers.Input(shape=(150, 150, 3)),

    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),

    layers.Dense(512, activation='relu'),
    layers.Dropout(0.6),

    layers.Dense(1, activation='sigmoid')
])

# ============================================
# STEP 6: COMPILE MODEL
# ============================================

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)
# ============================================
# STEP 7: TRAIN MODEL
# ============================================
history = model.fit(
    train_data,
    epochs=10,
    validation_data=val_data,
    callbacks=[early_stop]
)
# ============================================
# STEP 8: EVALUATE MODEL
# ============================================

test_loss, test_accuracy = model.evaluate(test_data)

print(f"\nTest Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# ============================================
# STEP 9: CONFUSION MATRIX AND METRICS
# ============================================

test_data.reset()

# Predict probabilities
probs = model.predict(test_data).ravel()

# Convert probabilities into class predictions
y_pred = (probs > 0.5).astype(int)

# Actual labels
y_true = test_data.classes

print("\nClass indices:", test_data.class_indices)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix Values:")
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

# Plot Confusion Matrix
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=categories
).plot(cmap="Blues", values_format="d")

plt.title("CNN - Confusion Matrix (Test Data)")
plt.tight_layout()
plt.savefig("cnn_confusion_matrix.png", dpi=200)
plt.show()

# Classification Report
print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=categories,
        digits=4
    )
)

# ROC-AUC
roc_auc = roc_auc_score(y_true, probs)

print(f"\nROC-AUC: {roc_auc:.4f}")

# ============================================
# STEP 10: TRAINING GRAPHS
# ============================================

plt.figure(figsize=(12, 4))

# Accuracy Graph
plt.subplot(1, 2, 1)

plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Loss Graph
plt.subplot(1, 2, 2)

plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')

plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig("cnn_training_graphs.png", dpi=200)
plt.show()
