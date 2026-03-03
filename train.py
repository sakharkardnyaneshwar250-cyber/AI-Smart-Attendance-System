import face_recognition
import os
import pickle
import cv2

dataset_path = "dataset"
encodings = []
names = []

for student in os.listdir(dataset_path):
    student_path = os.path.join(dataset_path, student)

    for img_name in os.listdir(student_path):
        img_path = os.path.join(student_path, img_name)

        image = cv2.imread(img_path)

        if image is None:
            print(f"Skipping invalid image: {img_name}")
            continue

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        boxes = face_recognition.face_locations(rgb)

        if len(boxes) == 0:
            print(f"No face found in: {img_name}")
            continue

        encoding = face_recognition.face_encodings(rgb, boxes)[0]

        encodings.append(encoding)
        names.append(student)

data = {"encodings": encodings, "names": names}

with open("encodings.pkl", "wb") as f:
    pickle.dump(data, f)

print("✅ Training Complete Successfully!")