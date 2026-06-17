import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam
import json
import os

# --- Configuration ---
DATA_DIR = 'data'
IMAGE_SIZE = (64, 64) # Smaller size for faster training with a simple model
BATCH_SIZE = 16 # Number of images processed at once during training
EPOCHS = 20 # Number of times the model sees the entire dataset. Adjust as needed.
LEARNING_RATE = 0.001
MODEL_SAVE_PATH = 'gesture_classifier_model.h5' # File to save your trained model
LABELS_SAVE_PATH = 'gesture_labels.json' # File to save your class names

# --- Data Generators ---
print("Preparing data generators...")
datagen = ImageDataGenerator(
    rescale=1./255, # Normalize pixel values from 0-255 to 0-1 (important for neural networks)
    validation_split=0.2, # Use 20% of data for validation (testing during training)
    # Simple data augmentation to make the model more robust to variations
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True,
)

# Flow from directory automatically finds subdirectories (classes)
train_generator = datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical', # Use 'categorical' for multiple classes (even if just 2)
    subset='training'
)

validation_generator = datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

NUM_CLASSES = train_generator.num_classes

# --- Save Class Labels ---
# Get the class names (which are the folder names)
class_names = list(train_generator.class_indices.keys())
with open(LABELS_SAVE_PATH, 'w') as f:
    json.dump(class_names, f)
print(f"Class labels saved to {LABELS_SAVE_PATH}")


# --- Build the Model (A simple Convolutional Neural Network - CNN) ---
print("Building the model...")
model = Sequential([
    # Convolutional layer: learns patterns like edges, shapes
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
    # Max Pooling: reduces image size, retains important features
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(), # Flattens the 2D data into a 1D vector
    Dense(128, activation='relu'), # A hidden layer
    Dense(NUM_CLASSES, activation='softmax') # Output layer: one neuron per class, softmax for probabilities
])

# --- Compile the Model ---\
print("Compiling the model...")
model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
              loss='categorical_crossentropy', # Appropriate loss for multi-class classification
              metrics=['accuracy']) # Track accuracy during training

model.summary() # Print a summary of the model's layers

# --- Train the Model ---\
print("Training the model...")
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=validation_generator,
    verbose=1 # Show training progress
)

# --- Save the Trained Model ---\
model.save(MODEL_SAVE_PATH)
print(f"\nModel training finished and saved to {MODEL_SAVE_PATH}")
