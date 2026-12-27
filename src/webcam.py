
import cv2
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path

from models.baseline_cnn import BaselineCNN


# Configuration
MODEL_PATH = Path("results/models/augmentation_best.pth")

CLASSES = [
    "Angry", "Disgust", "Fear", "Happy",
    "Neutral", "Sad", "Surprise"
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model = BaselineCNN(num_classes=7)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    accuracy = checkpoint.get("best_val_accuracy", 0)

    print("Model loaded successfully!")
    print(f"Best validation accuracy: {accuracy * 100:.2f}%")

    return model


def start_webcam(model):

    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    if face_detector.empty():
        raise RuntimeError("Face detector could not be loaded.")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Cannot access webcam.")

    print("Webcam started. Press Q to quit.")

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                print("Failed to capture webcam frame.")
                break

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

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

                face_tensor = torch.from_numpy(
                    face
                ).unsqueeze(0).unsqueeze(0)

                face_tensor = face_tensor.to(DEVICE)

                with torch.no_grad():

                    outputs = model(face_tensor)

                    probabilities = F.softmax(
                        outputs,
                        dim=1
                    )

                    confidence, predicted = torch.max(
                        probabilities,
                        dim=1
                    )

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
                    (x, max(y-10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

            cv2.imshow(
                "Facial Expression Recognition",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam closed successfully.")


def main():

    try:

        model = load_model()
        start_webcam(model)

    except Exception as error:

        print(f"Error: {error}")


if __name__ == "__main__":
    main()
