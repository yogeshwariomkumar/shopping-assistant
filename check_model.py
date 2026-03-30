from tensorflow.keras.models import load_model

# Load your model
model = load_model("skin_tone_cnn_model.h5")

# Check the input shape
print("Model input shape:", model.input_shape)

# Check the output shape
print("Model output shape:", model.output_shape)
