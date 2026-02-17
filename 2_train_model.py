import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# --- 1. Load Data ---
print("Loading Images...")

data = []
labels = []

# Map: with_mask -> 0, without_mask -> 1
categories = ['with_mask', 'without_mask']

for category in categories:
    path = os.path.join('dataset', category)
    if not os.path.exists(path):
        print(f"WARNING: Directory {path} not found. Please run 1_data_collector.py first.")
        continue
        
    for img_name in os.listdir(path):
        try:
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                img = cv2.resize(img, (100, 100))
                data.append(img)
                if category == 'with_mask':
                    labels.append(0) # Mask = 0
                else:
                    labels.append(1) # No Mask = 1
        except Exception as e:
            print(f"Error loading {img_name}: {e}")

if len(data) == 0:
    print("Error: No images found. Run 1_data_collector.py to collect data first!")
    exit()

data = np.array(data) / 255.0 # Normalize 0-1
data = np.reshape(data, (data.shape[0], 100, 100, 1)) # Reshape for CNN
labels = np.array(labels)
labels = to_categorical(labels) # One-hot encoding

print(f"Total Images: {len(data)}")
print(f"Labels: {labels.shape}")

x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)

# --- 2. Build Model ---
print("Building Model...")

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(100, 100, 1)),
    MaxPooling2D((2, 2)),
    
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    
    Flatten(),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dense(2, activation='softmax') # Binary output: Mask / No Mask
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# --- 3. Train Model ---
print("Training Model...")
history = model.fit(x_train, y_train, epochs=10, validation_data=(x_test, y_test))

# --- 4. Save Model ---
model.save('mask_detector.model.keras') # Saving in Keras format is better for newer TF ver
print("Model saved to 'mask_detector.model.keras'")

# --- 5. Plot Results (Optional) ---
try:
    plt.plot(history.history['loss'], label='loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.legend()
    plt.savefig('training_loss.png')
    print("Training graph saved as 'training_loss.png'")
except Exception as e:
    print(f"Could not save plot: {e}")
