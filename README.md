# 🎓 AI Smart Attendance System

An AI-powered real-time attendance system built using Python and Face Recognition technology.  
The system automatically detects faces using a webcam and marks attendance with Roll Number, Name, Class, Date, and Time.

## 🚀 Features
- Real-time face detection using OpenCV
- Face recognition using 128-d face encodings
- Automatic attendance logging
- Roll No, Name, Class extraction
- Date & Time auto entry
- CSV-based attendance storage
- Unknown face detection
- Adjustable recognition threshold

## 🛠 Technologies Used
- Python
- OpenCV
- face_recognition (dlib)
- NumPy
- Pandas
- Anaconda Environment

## 📂 Project Workflow
1. Capture student dataset
2. Train model to generate face encodings
3. Real-time webcam detection
4. Match face with trained data
5. Store attendance in CSV file

## ▶ How to Run
1. Create conda environment
2. Install dependencies
3. Run capture.py
4. Run train.py
5. Run app.py
