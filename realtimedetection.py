import cv2
import numpy as np
from tensorflow.keras.models import load_model

# -------------------------
# 1️⃣ Start Camera FIRST
# -------------------------
print("Starting camera...")

webcam = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not webcam.isOpened():
    print("❌ Camera not opened")
    exit()

print("✅ Camera opened successfully")

# -------------------------
# 2️⃣ Load Model
# -------------------------
print("Loading model...")

try:
    model = load_model(r"C:\Users\LENOVO\OneDrive\Desktop\face emotion detection\emotion_model.keras")
    print("✅ Model loaded successfully")
except Exception as e:
    print("❌ Model loading failed:", e)
    exit()

# -------------------------
# 3️⃣ Load Haar Cascade
# -------------------------
haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(haar_file)

# Emotion labels
labels = {
    0: 'angry',
    1: 'disgust',
    2: 'fear',
    3: 'happy',
    4: 'neutral',
    5: 'sad',
    6: 'surprise'
}

def extract_features(image):
    feature = np.array(image)
    feature = feature.reshape(1, 48, 48, 1)
    return feature / 255.0

print("Starting detection loop...")

# -------------------------
# 4️⃣ Detection Loop
# -------------------------
while True:
    ret, frame = webcam.read()

    if not ret:
        print("❌ Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (48, 48))

        img = extract_features(face_img)

        prediction = model.predict(img, verbose=0)
        emotion_label = labels[np.argmax(prediction)]

        # Draw rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        # Put emotion text
        cv2.putText(frame, emotion_label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 0), 2)

    cv2.imshow("Emotion Detection", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exiting...")
        break

webcam.release()
cv2.destroyAllWindows()