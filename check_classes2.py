from tensorflow.keras.models import load_model

model = load_model("model/model.h5")

print("\n=== MODEL SUMMARY ===")
model.summary()

# Last layer
last_layer = model.layers[-1]

print("\n=== LAST LAYER INFO ===")
print("Layer type:", type(last_layer))

# Try 1: units attribute (Dense layer)
try:
    print("Units:", last_layer.units)
except:
    print("No .units attribute")

# Try 2: output shape from model output
try:
    print("Model output shape:", model.output_shape)
    print("Number of classes (model.output_shape[-1]):", model.output_shape[-1])
except:
    print("Couldn't read model.output_shape")
