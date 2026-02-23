from flask import Flask, render_template, request, jsonify
import joblib
from pymongo import MongoClient
from datetime import datetime

app = Flask(__name__)

# Load trained model
model = joblib.load("medical_model.pkl")

# Connect to Local MongoDB
client = MongoClient("mongodb://localhost:27017/")
db = client["medical_db"]
collection = db["predictions"]

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")

    if not text:
        return jsonify({"prediction": "No input provided"})

    prediction = model.predict([text])[0]

    # Store in MongoDB
    collection.insert_one({
        "input_text": text,
        "predicted_label": prediction,
        "timestamp": datetime.now()
    })

    return jsonify({"prediction": prediction})


if __name__ == "__main__":
    app.run(debug=True)
