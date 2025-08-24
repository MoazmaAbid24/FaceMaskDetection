# src/detect_mask.py

import cv2
import numpy as np
import tensorflow as tf
from utils import load_face_detector, detect_faces

# Model load karo
MODEL_PATH = "models/mask_detector.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Face detector load karo
face_cascade = load_face_detector()

IMG_SIZE = 224

def predict_mask(face_img):
    """
    Ek single face image ko predict karta hai (mask / no mask)
    """
    face_resized = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
    face_resized = face_resized.astype("float") / 255.0
    face_resized = np.expand_dims(face_resized, axis=0)
    pred = model.predict(face_resized)[0][0]

    if pred < 0.5:
        return "Mask", (0, 255, 0)   # Green
    else:
        return "No Mask", (0, 0, 255)  # Red


def detect_from_image(image_path):
    """
    Ek single image file par detection kare
    """
    frame = cv2.imread(image_path)
    faces = detect_faces(face_cascade, frame)

    for (x, y, w, h) in faces:
        face_img = frame[y:y+h, x:x+w]
        label, color = predict_mask(face_img)
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

    cv2.imshow("Image Detection", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def detect_from_webcam():
    """
    Real-time webcam detection kare
    """
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = detect_faces(face_cascade, frame)

        for (x, y, w, h) in faces:
            face_img = frame[y:y+h, x:x+w]
            label, color = predict_mask(face_img)
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        cv2.imshow("Mask Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # Image detection example
    # detect_from_image("test.jpg")

    # Webcam detection
    detect_from_webcam()
