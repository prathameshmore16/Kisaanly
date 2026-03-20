from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Input

# Create a very simple model for testing
model = Sequential([
    Input(shape=(128, 128, 3)),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(2, activation='softmax')  # 2 output classes: Healthy, Diseased
])

# Save it in the 'model' folder
model.save('model/crop_model.h5')

print("✅ Dummy model created and saved successfully!")
