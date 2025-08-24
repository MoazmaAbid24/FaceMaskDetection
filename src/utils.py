# src/utils.py

import cv2

def load_face_detector():
    """
    OpenCV ka pre-trained Haar Cascade detector load karta hai
    """
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return face_cascade

def detect_faces(face_cascade, frame):
    """
    Frame me faces detect karta hai
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    return faces
