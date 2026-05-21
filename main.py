import os
import time
import urllib.request

# Force OpenCV/Qt5 à utiliser XWayland plutôt que le backend Wayland natif,
# sans quoi cv2.imshow produit une fenêtre noire sous Wayland.
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from recognizer import GestureRecognizer

HAND_MODEL = "hand_landmarker.task"
FACE_MODEL = "face_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

# Connexions entre les landmarks de la main pour le dessin
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # pouce
    (0, 5), (5, 6), (6, 7), (7, 8),         # index
    (0, 9), (9, 10), (10, 11), (11, 12),    # majeur
    (0, 13), (13, 14), (14, 15), (15, 16),  # annulaire
    (0, 17), (17, 18), (18, 19), (19, 20),  # auriculaire
    (5, 9), (9, 13), (13, 17),              # paume
]

# Indices des points de référence du visage affichés à l'écran (bouche, joues)
FACE_DEBUG_POINTS = [13, 234, 454]


def _download_if_missing(path, url):
    if not os.path.exists(path):
        print(f"Téléchargement de {path}…", flush=True)
        urllib.request.urlretrieve(url, path)
        print("Terminé.", flush=True)


def _draw_hand(frame, landmarks, w, h):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 180, 255), 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 4, (255, 255, 255), -1)


def _draw_face_refs(frame, face_lm, w, h):
    for idx in FACE_DEBUG_POINTS:
        lm = face_lm[idx]
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 6, (60, 220, 60), -1)


def _render_sign(frame, sign, w, h):
    bar_h = 90
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    font = cv2.FONT_HERSHEY_DUPLEX
    scale, thick = 2.2, 3
    (tw, th), _ = cv2.getTextSize(sign, font, scale, thick)
    x = (w - tw) // 2
    y = h - (bar_h - th) // 2
    cv2.putText(frame, sign, (x, y), font, scale, (255, 255, 255), thick, cv2.LINE_AA)


def main():
    _download_if_missing(HAND_MODEL, HAND_MODEL_URL)
    _download_if_missing(FACE_MODEL, FACE_MODEL_URL)

    hand_opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    face_opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )

    recognizer = GestureRecognizer()
    cap = cv2.VideoCapture(0)
    last_ts = -1

    with (
        vision.HandLandmarker.create_from_options(hand_opts) as hand_det,
        vision.FaceLandmarker.create_from_options(face_opts) as face_det,
    ):
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Timestamp monotone requis par le mode VIDEO de MediaPipe
            ts = int(time.time() * 1000)
            if ts <= last_ts:
                ts = last_ts + 1
            last_ts = ts

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            hand_res = hand_det.detect_for_video(mp_img, ts)
            face_res = face_det.detect_for_video(mp_img, ts)

            for hand_lm in hand_res.hand_landmarks:
                _draw_hand(frame, hand_lm, w, h)

            if face_res.face_landmarks:
                _draw_face_refs(frame, face_res.face_landmarks[0], w, h)

            sign = recognizer.update(hand_res, face_res)
            if sign:
                _render_sign(frame, sign, w, h)

            cv2.imshow("LSF — Reconnaissance en direct", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
