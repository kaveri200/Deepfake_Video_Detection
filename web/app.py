from flask import Flask, request, render_template, url_for, redirect, session
import os
from pathlib import Path
from PIL import Image
import numpy as np
import tensorflow as tf

# ------------------------------
# FIX MATPLOTLIB GUI ERRORS
# ------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------
# GRAD-CAM IMPORTS
# ------------------------------
from src.gradcam import make_gradcam_heatmap, overlay_heatmap_on_image, get_last_conv_layer_name
from tensorflow.keras.applications.xception import preprocess_input


# ---------------------------------------------------------
# PATHS & DIRECTORIES
# ---------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
UPLOADS = Path(__file__).resolve().parent / "uploads"
STATIC = Path(__file__).resolve().parent / "static"
FRAMES_DIR = STATIC / "frames"

UPLOADS.mkdir(exist_ok=True)
STATIC.mkdir(exist_ok=True)
FRAMES_DIR.mkdir(exist_ok=True)

CHECKPOINTS = ROOT / "checkpoints"
MODEL_PATH = CHECKPOINTS / "xception_final.h5"


# ---------------------------------------------------------
# FLASK APP
# ---------------------------------------------------------
app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = "secret123"


# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------
model = None
last_conv_name = None

if MODEL_PATH.exists():
    try:
        model = tf.keras.models.load_model(str(MODEL_PATH))
        last_conv_name = get_last_conv_layer_name(model)
        print("Model loaded. Last conv layer:", last_conv_name)
    except Exception as e:
        print("ERROR loading model:", e)
else:
    print("Model not found at:", MODEL_PATH)


# ---------------------------------------------------------
# IMAGE PREPARATION
# ---------------------------------------------------------
def prepare_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img_resized = img.resize((299, 299))
    arr = np.array(img_resized).astype("float32")
    processed = preprocess_input(arr)
    return processed, np.array(img_resized)


# ---------------------------------------------------------
# EXTRACT FRAMES FROM VIDEO
# ---------------------------------------------------------
def extract_frames(video_path, max_frames=8):
    import cv2
    cap = cv2.VideoCapture(str(video_path))

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        return []

    # Clean old frames
    for f in FRAMES_DIR.glob("*.jpg"):
        f.unlink()

    frame_interval = max(total // max_frames, 1)

    saved_frames = []
    count = 0
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % frame_interval == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)

            frame_name = f"frame_{frame_id}.jpg"
            save_path = FRAMES_DIR / frame_name
            img.save(save_path)

            saved_frames.append(frame_name)
            frame_id += 1

            if frame_id >= max_frames:
                break

        count += 1

    cap.release()
    return saved_frames


# ---------------------------------------------------------
# PIE CHART BASED ON FINAL LABEL
# ---------------------------------------------------------
def generate_pie_chart_from_label(final_label, save_path):

    if final_label == "FAKE":
        sizes = [85, 15]  # mostly red
    else:
        sizes = [5, 95]  # mostly green

    labels = ["Fake", "Real"]
    colors = ["red", "green"]

    plt.figure(figsize=(5, 5))
    plt.pie(
        sizes,
        labels=labels,
        colors=colors,
        autopct='%1.1f%%',
        startangle=140,
        textprops={'color': "white"}
    )
    plt.title("Confidence Score", color="white")
    plt.savefig(save_path, transparent=True)
    plt.close()


# ---------------------------------------------------------
# ROUTES
# ---------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload")
def upload_page():
    return render_template("upload.html")


# ---------------------------------------------------------
# PREDICT
# ---------------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return "Model not loaded.", 500

    file = request.files.get("file")
    if not file:
        return "No file uploaded", 400

    filename = file.filename
    save_path = UPLOADS / filename
    file.save(save_path)

    import time
    start_time = time.time()

    # -------------------- VIDEO -----------------------
    if filename.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        import cv2
        cap = cv2.VideoCapture(str(save_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        middle = total // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, middle)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            return "Failed to extract video frame", 500

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame)

        img_path = UPLOADS / (filename + "_frame.jpg")
        img.save(img_path)

        proc_img, rgb_img = prepare_image(img_path)

        frames = extract_frames(save_path)

    else:
        # -------------------- IMAGE -----------------------
        proc_img, rgb_img = prepare_image(save_path)
        frames = [filename]

    # -------------------- PREDICT -----------------------
    x = np.expand_dims(proc_img, 0)
    prob_fake = float(model.predict(x)[0][0])
    fake_percentage = round(prob_fake * 100, 2)

    # -------------------- LABEL -------------------------
    final_label = "REAL" if fake_percentage < 0.40 else "FAKE"

    # -------------------- PIE CHART ---------------------
    chart_path = STATIC / "pie_chart.png"
    generate_pie_chart_from_label(final_label, chart_path)

    # -------------------- GRAD-CAM ----------------------
    heatmap = make_gradcam_heatmap(x, model, last_conv_name)
    overlay = overlay_heatmap_on_image(rgb_img, heatmap)
    Image.fromarray(overlay).save(STATIC / "result.jpg")

    # -------------------- SAVE SESSION ------------------
    session["frames"] = frames
    session["frames_count"] = len(frames)
    session["processing_time"] = round(time.time() - start_time, 2)
    session["confidence_percent"] = fake_percentage
    session["label"] = final_label

    # -------------------- RESULT PAGE -------------------
    return render_template(
        "result.html",
        label=final_label,
        chart_url="pie_chart.png",
        img_url="result.jpg"
    )


# ---------------------------------------------------------
# DETAILS PAGE
# ---------------------------------------------------------
@app.route("/details")
def details_page():
    return render_template(
        "details.html",
        frames=session.get("frames", []),
        frames_count=session.get("frames_count", 0),
        processing_time=session.get("processing_time", 0),
        confidence_percent=session.get("confidence_percent", 0)
    )


# ---------------------------------------------------------
# RUN
# ---------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
