#!/usr/bin/env python
# coding: utf-8

# In[8]:


import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.optimizers import Adam

# =========================
# PARAMETERS
# =========================
IMG_SIZE = 224  # ResNet50 requires 224x224 input
BATCH_SIZE = 32
EPOCHS = 30
DATA_DIR = r"C:\Users\eshad\OneDrive\Desktop\FCDS_Dataset"
MODEL_SAVE_PATH = "resnet50_currency_classifier.keras"

# =========================
# CALLBACKS
# =========================
checkpoint = ModelCheckpoint(
    MODEL_SAVE_PATH, monitor='val_accuracy', save_best_only=True, verbose=1
)

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# =========================
# DATA GENERATOR
# =========================
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

train_data = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

val_data = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

# =========================
# RESNET50 BASE MODEL
# =========================
base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze base model layers
base_model.trainable = False

# Custom top layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# =========================
# COMPILE MODEL
# =========================
model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])

# =========================
# TRAINING
# =========================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[checkpoint, early_stop]
)

# =========================
# PLOT TRAINING CURVE
# =========================
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.show()


# In[9]:


import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# =========================
# Load Saved Model
# =========================
model = load_model("resnet50_currency_classifier.keras")

# =========================
# Prepare Validation Data Again
# =========================
eval_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

val_generator = eval_datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=1,
    class_mode='binary',
    subset='validation',
    shuffle=False
)

# =========================
# Predict and Evaluate
# =========================
y_pred = model.predict(val_generator, verbose=1)
y_pred_labels = (y_pred > 0.5).astype(int)
y_true = val_generator.classes

# =========================
# Generate Classification Report
# =========================
report = classification_report(y_true, y_pred_labels, target_names=['Counterfeit', 'Genuine'], output_dict=True)
df_report = pd.DataFrame(report).transpose()

# =========================
# Display as Table
# =========================
print("✅ Model Evaluation Report:\n")
print(df_report[['precision', 'recall', 'f1-score', 'support']].round(4))

# Optionally, save to CSV
df_report.to_csv("resnet50_evaluation_report.csv", index=True)


# In[11]:


import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt

# =========================
# PARAMETERS
# =========================
IMG_SIZE = 224
MODEL_PATH = "resnet50_currency_classifier.keras"  # Path to your trained model
CLASS_NAMES = ['Counterfeit', 'Authentic']  # 0 = Counterfeit, 1 = Authentic

# =========================
# LOAD MODEL
# =========================
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# =========================
# PREDICTION FUNCTION
# =========================
def predict_currency(img_path):
    # Load image
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0  # Rescale
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)[0][0]
    label = CLASS_NAMES[int(round(prediction))]

    # Display
    plt.imshow(img)
    plt.axis('off')
    plt.title(f"Prediction: {label} ({prediction:.2f})")
    plt.show()

    print(f"✅ The note is likely: {label} (Confidence: {prediction:.2f})")

# =========================
# USAGE EXAMPLE
# =========================
img_path = r"C:\Users\eshad\OneDrive\Desktop\FCDS_Dataset\train\fake\fakes-Notes (47).jpg" # Change this
predict_currency(img_path)


# In[ ]:




