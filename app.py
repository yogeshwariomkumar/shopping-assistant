import os
import threading
import webbrowser
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from predict_skin_tone import predict_skin_tone
from recommend_clothes import recommend_clothes
from PIL import Image
import base64
import io

# Folder setup
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        gender = request.form.get("gender")
        dress_type = request.form.get("dress_type")
        use_webcam = request.form.get("use_webcam") == "true"
        uploaded_file = request.files.get("file")

        image_path = None

        if use_webcam:
            img_data = request.form.get("captured_image")
            if not img_data:
                return jsonify({"error": "No captured image!"})
            img_bytes = base64.b64decode(img_data.split(",")[1])
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            filename = "webcam_capture.jpg"
            image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            img.save(image_path)
        elif uploaded_file:
            filename = secure_filename(uploaded_file.filename)
            image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            uploaded_file.save(image_path)
        else:
            return jsonify({"error": "No image provided!"})

        # Predict skin tone
        skin_tone = predict_skin_tone(image_path)

        # Recommend clothes
        recommendations = recommend_clothes(skin_tone, gender, dress_type)

        return jsonify({
            "skin_tone": skin_tone,
            "image_path": image_path.replace("static/", "static/"),
            "recommendations": recommendations
        })

    except Exception as e:
        return jsonify({"error": str(e)})

def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000/")

if __name__ == "__main__":
    threading.Timer(1.0, open_browser).start()
    app.run(debug=True)
