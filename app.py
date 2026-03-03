import face_recognition
import cv2
import pickle
import pandas as pd
from datetime import datetime
import os
import numpy as np

if not os.path.exists("encodings.pkl"):
    print("Run train.py first")
    exit()

with open("encodings.pkl", "rb") as f:
    data = pickle.load(f)

known_encodings = data["encodings"]
known_data = data["names"]

if not os.path.exists("attendance.csv"):
    df = pd.DataFrame(columns=["Roll No", "Name", "Class", "Date", "Time"])
    df.to_csv("attendance.csv", index=False)

marked = set()

video = cv2.VideoCapture(0)

print("System Started... Press Q to Exit")

while True:
    ret, frame = video.read()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb)
    face_encodings = face_recognition.face_encodings(rgb, face_locations)

    for encoding, location in zip(face_encodings, face_locations):

        face_distances = face_recognition.face_distance(known_encodings, encoding)
        best_match_index = np.argmin(face_distances)

        name_display = "Unknown"

        if face_distances[best_match_index] < 0.45:
            full_data = known_data[best_match_index]

            roll, name, class_name = full_data.split("_")

            name_display = f"{roll} {name}"

            unique_key = roll + str(datetime.now().date())

            if unique_key not in marked:
                marked.add(unique_key)

                now = datetime.now()
                date = now.strftime("%Y-%m-%d")
                time = now.strftime("%H:%M:%S")

                new_entry = pd.DataFrame(
                    [[roll, name, class_name, date, time]],
                    columns=["Roll No", "Name", "Class", "Date", "Time"]
                )

                new_entry.to_csv("attendance.csv", mode="a", header=False, index=False)

                print(f"Attendance Marked: {roll} {name}")

        top, right, bottom, left = location
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name_display, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0), 2)

    cv2.imshow("AI Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()