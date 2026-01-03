from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import base64

app = Flask(__name__)

# Load Haar Cascade safely
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/detect")
def detect():
    return render_template("detect.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route("/process_frame", methods=["POST"])
def process_frame():
    try:
        data = request.json["image"]
        image_data = data.split(",")[1]

        img_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,255), 2)

        _, buffer = cv2.imencode(".jpg", frame)
        processed = base64.b64encode(buffer).decode("utf-8")

        return jsonify({
            "success": True,
            "face_count": len(faces),
            "image": "data:image/jpeg;base64," + processed
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
