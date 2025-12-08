#!/usr/bin/env python3

import cv2
import os
import numpy as np
from pathlib import Path
from mtcnn.mtcnn import MTCNN
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_videos"
FRAMES_DIR = ROOT / "data" / "frames"

detector = MTCNN()

def detect_and_crop_face(img):
    """Detect largest face & safely crop."""
    results = detector.detect_faces(img)

    if len(results) == 0:
        return None

    # pick the largest detected face
    largest = max(results, key=lambda x: x['box'][2] * x['box'][3])
    x, y, w, h = largest['box']

    # ensure values are safe
    x = max(0, x)
    y = max(0, y)
    w = max(1, w)
    h = max(1, h)

    # expand box
    pad = 20
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, img.shape[1])
    y2 = min(y + h + pad, img.shape[0])

    face = img[y1:y2, x1:x2]

    # Skip invalid crops
    if face.size == 0:
        return None

    # Skip very small faces (avoid shape issues)
    if face.shape[0] < 20 or face.shape[1] < 20:
        return None

    return face



def extract_from_video(video_path, out_dir, fps_sample=1, size=(299,299)):
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = int(max(1, fps // fps_sample))
    
    i = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if i % step == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            face = detect_and_crop_face(frame_rgb)
            if face is None:
                i += 1
                continue  # Skip frames without face

            if face is None:
                i += 1
                continue

            # double check face size
            if face.shape[0] < 20 or face.shape[1] < 20:
                i += 1
                continue

            face = cv2.resize(face, size)

            
            save_path = out_dir / f"{video_path.stem}_{saved:05d}.jpg"
            cv2.imwrite(str(save_path), cv2.cvtColor(face, cv2.COLOR_RGB2BGR))
            saved += 1

        i += 1

    cap.release()
    return saved

def main(fps_sample=3, size=(299,299)):
    print("Extracting faces using MTCNN…")
    for label in ["real", "fake"]:
        video_dir = RAW_DIR / label
        out_label_dir = FRAMES_DIR / label
        out_label_dir.mkdir(parents=True, exist_ok=True)

        videos = sorted(video_dir.glob("*.*"))
        print(f"[{label.upper()}] Found {len(videos)} videos")

        for v in tqdm(videos):
            extract_from_video(v, out_label_dir, fps_sample=fps_sample, size=size)

if __name__ == "__main__":
    main()
