import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras import layers, models

# Load the VGG16 architecture pre-trained on ImageNet but without the top classifier
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
# Freeze the base model to keep pre-trained patterns and avoid re-training them
base_model.trainable = False

# Build a custom sequential model on top of the frozen VGG16 base
model = models.Sequential([
    base_model,
    layers.Flatten(), # Convert feature maps into a 1D vector
    layers.Dense(128, activation='relu'), # Hidden layer for complex pattern recognition
    layers.Dropout(0.5), # Regularization to prevent overfitting during training
    layers.Dense(1, activation='sigmoid') # Binary output: Stressed vs Not Stressed
])

# Load the trained weights from the local H5 file[cite: 1]
model.load_weights('stress10frames.weights.h5')

# Initialize webcam for real-time video capture
cap = cv2.VideoCapture(0)

while True:
    # Capture each frame from the camera
    ret, frame = cap.read()
    if not ret:
        break

    # Image Preprocessing: Match the format expected by VGG16
    img = cv2.resize(frame, (224, 224)) # Resize to 224x224
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Convert OpenCV BGR to RGB
    img = np.expand_dims(img, axis=0) # Add batch dimension (1, 224, 224, 3)
    img = preprocess_input(img) # Apply VGG16 specific scaling/normalization

    # Perform inference and get the prediction score
    pred = model.predict(img, verbose=0)[0][0]

    # Classification logic based on a custom threshold (0.80 for higher precision)
    if pred > 0.80:
        label = "STRESSED"
        color = (0, 0, 255) # Red color for Stressed
    else:
        label = "NOT STRESSED"
        color = (0, 255, 0) # Green color for Not Stressed

    # Overlay the label and confidence score on the original video frame
    cv2.putText(frame, f"{label} ({pred:.2f})", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    # Display the result in a window
    cv2.imshow("Stress Detection", frame)

    # Break loop if 'q' key is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup: release the webcam and close all windows
cap.release()
cv2.destroyAllWindows()