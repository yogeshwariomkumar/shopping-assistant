from tensorflow.keras.models import load_model

# Load your trained model
model = load_model("best_skin_tone_cnn_model.h5")  # or your actual filename

# Print the model summary
model.summary()
