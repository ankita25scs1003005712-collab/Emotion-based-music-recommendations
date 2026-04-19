import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)
mp_drawing = mp.solutions.drawing_utils

# VERY basic rule-based emotion detector (no ML, instant)
def classify_emotion(landmarks):
    # Mouth opening
    top_lip = landmarks[13]
    bottom_lip = landmarks[14]

    mouth_open = abs(top_lip.y - bottom_lip.y)

    # Eyebrow raising
    left_brow = landmarks[65]
    left_eye_top = landmarks[159]
    brow_raise = abs(left_brow.y - left_eye_top.y)

    if mouth_open > 0.03 and brow_raise > 0.02:
        return "surprise"
    elif mouth_open > 0.025:
        return "happy"
    elif brow_raise < 0.008:
        return "angry"
    else:
        return "neutral"

def get_emotion(frame):
    h, w = frame.shape[:2]
    results = face_mesh.process(frame)

    if not results.multi_face_landmarks:
        return "neutral"

    landmarks = []
    for lm in results.multi_face_landmarks[0].landmark:
        landmarks.append(lm)

    return classify_emotion(landmarks)

if __name__ == "__main__":
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)

        emotion = get_emotion(frame)
        cv2.putText(frame, f"Emotion: {emotion}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.imshow("UltraFast Emotion Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
