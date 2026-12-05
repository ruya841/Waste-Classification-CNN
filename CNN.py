from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os
import pandas as pd
#https://www.kaggle.com/datasets/sujaykapadnis/cnn-waste-classification-image-dataset

dataset_path = "waste"
categories = ["organic", "recyclable"]

image_paths = []
labels = []

for category in categories:
    folder_path = os.path.join(dataset_path, category,category)

    for image in os.listdir(folder_path):
        image_path = os.path.join(folder_path, image)

        image_paths.append(image_path)
        labels.append(category)

# ====prepare the image====

# split the dataset into 80% training 20% (validation+test) 10% for each

# First split: 80% training, 20% remaining
X_train, X_temp, y_train, y_temp = train_test_split(
    image_paths,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# Second split: 10% validation, 10% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)
#===========================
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
train_datagen = ImageDataGenerator(
    rescale=1./255
)

test_datagen = ImageDataGenerator(
    rescale=1./255
)

train_data = train_datagen.flow_from_dataframe(
    dataframe=train_df,
    x_col='filename',
    y_col='class',
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary',
    shuffle=True
)

val_data = test_datagen.flow_from_dataframe(
    dataframe=val_df,
    x_col='filename',
    y_col='class',
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

test_data = test_datagen.flow_from_dataframe(
    dataframe=test_df,
    x_col='filename',
    y_col='class',
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

# built the models
# ============================================
model = models.Sequential([
    # Layer 1
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    layers.MaxPooling2D(2, 2),

    # Layer 2
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    # Layer 3
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    #convert the images into numbers
    layers.Flatten(),

    # neural network
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

# ============================================
#step 5 prepare the model to training process
# ============================================
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ============================================
# step 6: training the  model
# ============================================
history = model.fit(
    train_data,
    epochs=10,
    validation_data=val_data
)

# ============================================
# step7: evaluate the model
# ============================================
test_loss, test_accuracy = model.evaluate(test_data)
print(f" Model accuracy on the test data: {test_accuracy*100:.2f}%")

# ============================================
# step8: graphs
# ============================================
plt.figure(figsize=(12, 4))

# accuracy graph
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy')
plt.legend()

# loss gragh
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss')
plt.legend()

plt.show()