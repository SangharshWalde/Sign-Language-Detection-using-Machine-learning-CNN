import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import TensorBoard

# Data paths (assuming repo is cloned in current directory)
train_dir = 'aslsigndataset/splitdataset48x48/train'
val_dir = 'aslsigndataset/splitdataset48x48/val'

# Helper to check if data exists
if not os.path.exists(train_dir):
    print(f"Error: Training directory not found at {train_dir}")
    print("Please make sure 'aslsigndataset' repository is cloned and split.")
    # Fallback to split.py logic if aslsigndataset repo structure isn't exactly as expected 
    # but for now we follow the notebook's expectation
    exit(1)

# Generators
train_datagen = ImageDataGenerator(rescale=1./255)
val_datagen = ImageDataGenerator(rescale=1./255)

batch_size = 128
target_size = (48, 48)

print("Loading training data...")
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=target_size,
    batch_size=batch_size,
    class_mode='categorical',
    color_mode='grayscale'
)

print("Loading validation data...")
validation_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=target_size,
    batch_size=batch_size,
    class_mode='categorical',
    color_mode='grayscale'
)

class_names = list(train_generator.class_indices.keys())
print("Classes:", class_names)

# Model Definition
model = Sequential()
# convolutional layers
model.add(Conv2D(128, kernel_size=(3,3), activation='relu', input_shape=(48,48,1)))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.4))

model.add(Conv2D(256, kernel_size=(3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.4))

model.add(Conv2D(512, kernel_size=(3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.4))

model.add(Conv2D(512, kernel_size=(3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Dropout(0.4))

model.add(Flatten())
# fully connected layers
model.add(Dense(512, activation='relu'))
model.add(Dropout(0.4))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.3))
# output layer
model.add(Dense(6, activation='softmax'))

model.summary()

model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])

# Train
if not os.path.exists("Logs"):
    os.mkdir("Logs")
logdir = os.path.join("Logs")
tensorboard_callback = TensorBoard(log_dir=logdir)

print("Starting training...")
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // batch_size,
    epochs=1, # Reduced to 1 for debugging
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // batch_size,
    callbacks=[tensorboard_callback]
)

# Save Model
print("Saving model...")
try:
    model_json = model.to_json()
    with open("signlanguagedetectionmodel48x48.json", "w") as json_file:
        json_file.write(model_json)
    
    save_path = os.path.abspath("signlanguagedetectionmodel48x48.weights.h5")
    print(f"Attempting to save weights to: {save_path}")
    model.save_weights("signlanguagedetectionmodel48x48.weights.h5")
    print("Model saved to disk.")
except Exception as e:
    print(f"Error saving model: {e}")
