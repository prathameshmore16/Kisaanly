from tensorflow.keras.models import load_model
import numpy as np

MODEL_PATH = "model/model.h5"

print("Loading model...")
model = load_model(MODEL_PATH)

try:
    # Try reading class indices saved in the model (if available)
    if hasattr(model, "class_names"):
        print("Model contains class_names:", model.class_names)
    elif hasattr(model, "labels"):
        print("Model contains labels:", model.labels)
    else:
        print("Model does not store class_names internally.")
except Exception as e:
    print("Error checking model attributes:", e)

# Print model output layer shape
print("\nOutput layer shape (num classes):")
print(model.layers[-1].output_shape)

# Number of final classes
try:
    num_classes = model.layers[-1].units
    print("\nDetected number of classes:", num_classes)
except:
    print("Could not detect class count from model.")
