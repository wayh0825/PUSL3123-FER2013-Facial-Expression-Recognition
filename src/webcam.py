import cv2
import torch
import torch.nn.functional as F
import numpy as np

from models.baseline_cnn import BaselineCNN


# Configuration
MODEL_PATH = "results/models/augmentation_best.pth"

CLASSES = [
    "Angry", "Disgust", "Fear", "Happy",
    "Neutral", "Sad", "Surprise"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load trained model
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = BaselineCNN(num_classes=7)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

print("Model loaded successfully!")
print("Best validation accuracy:", checkpoint["best_val_accuracy"])


# Face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot access webcam.")
    exit()

print("Webcam started. Press Q to quit.")


while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        face = cv2.resize(face, (48, 48))

        face = face.astype(np.float32) / 255.0
        face = (face - 0.5) / 0.5

        face_tensor = torch.tensor(face).unsqueeze(0).unsqueeze(0)
        face_tensor = face_tensor.to(DEVICE)

        with torch.no_grad():

            outputs = model(face_tensor)
            probabilities = F.softmax(outputs, dim=1)

            confidence, predicted = torch.max(probabilities, 1)

            emotion = CLASSES[predicted.item()]
            confidence_value = confidence.item() * 100

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        label = f"{emotion}: {confidence_value:.1f}%"

        cv2.putText(
            frame,
            label,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Facial Expression Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()