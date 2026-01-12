from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow import keras
import numpy as np
from PIL import Image
import io

app = Flask(__name__)
CORS(app)

model = keras.models.load_model("cnn_dataset_face_analyse.h5")

@app.route("/")
def home():
    return "WomenOSense API Running"

@app.route("/api/face-analysis", methods=["POST"])
def api_face_analysis():
    if "file" not in request.files:
        return jsonify({"error": "no image"}), 400

    file = request.files["file"]
    img = Image.open(file).resize((224,224))
    arr = np.array(img) / 255.0
    arr = arr.reshape(1,224,224,3)

    pred = model.predict(arr)
    label_index = int(pred.argmax())

    classes = ["blackheads", "papules"]
    label = classes[label_index]

    return jsonify({
        "label": label
    })
