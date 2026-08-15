import cv2
import winsound
import threading
import os
from datetime import datetime

# Webcam capture
cap = cv2.VideoCapture(0)

# Haar cascade face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Audio control
sound_played = False
AUDIO_FILE = "doorbell.wav"

# Face detection counter
face_count = 0
REQUIRED_FRAMES = 5


# Function to play audio
def ringbell():
    winsound.PlaySound(AUDIO_FILE, winsound.SND_FILENAME)


# Create folder for snapshots
SNAPSHOT_FOLDER = "snapshots"
os.makedirs(SNAPSHOT_FOLDER, exist_ok=True)


while True:
    ret, frame = cap.read()

    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=7,
        minSize=(80, 80)
    )

    # Draw rectangle around detected faces
    for (x, y, w, h) in faces:
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    # Face detected
    if len(faces) > 0:

        face_count += 1

        # Ring only after face is detected continuously
        if face_count >= REQUIRED_FRAMES and not sound_played:

            threading.Thread(target=ringbell).start()
            sound_played = True

            # Save snapshot
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            snapshot_path = os.path.join(
                SNAPSHOT_FOLDER,
                f"face_{timestamp}.jpg"
            )

            cv2.imwrite(snapshot_path, frame)

    # No face detected
    else:

        face_count = 0
        sound_played = False

    # Show camera
    cv2.imshow('Smart Doorbell', frame)

    # Press Q to quit
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()