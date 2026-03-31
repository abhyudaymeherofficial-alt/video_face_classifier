import os
import cv2 as cv
import numpy as np


people=[]
DIR= r"D:\pythontrail1\images\video_recognizer_face"

for i in os.listdir(DIR):
    people.append(i)
print(people)

haar_cascade=cv.CascadeClassifier("haar_face.xml")

features=[]
labels=[]

def create_train():
    for person in people:
        path=os.path.join(DIR,person)
        label_index=people.index(person)

        for video in os.listdir(path):
             video_path=os.path.join(path,video)

             capture=cv.VideoCapture(video_path)
             while True:
                 isTrue, frame = capture.read()
                 if not isTrue or frame is None:
                     break
                 frame_resized = cv.resize(frame,(300,300))
                 grey = cv.cvtColor(frame_resized, cv.COLOR_BGR2GRAY)
                 faces_rect = haar_cascade.detectMultiScale(grey, scaleFactor=1.1, minNeighbors=3)
                 for (x,y,w,h) in faces_rect:
                    faces_roi=grey[y:y+h,x:x+w]
                    features.append(faces_roi)
                    labels.append(label_index)
             capture.release()

create_train()
print("Training done =======================")

# Convert lists to NumPy arrays
features=np.array(features,dtype="object") #dtype="object" because images have different sizes
labels=np.array(labels)

print(f'Length of the feature = {len(features)}')
print(f'Length of the labels = {len(labels)}')

face_recognizer=cv.face.LBPHFaceRecognizer_create()

face_recognizer.train(features,labels)

face_recognizer.save("face_trained.yml")
np.save("features.npy", features)
np.save("labels.npy", labels)

'''
What is .yml?

.yml (or .yaml) = YAML Ain’t Markup Language
A human-readable data format
Stores structured data (like settings, model parameters)

📦 In your case:
This file stores:
Trained face recognition model
Learned patterns from LBPH algorithm
👉 Think of it like:
"Brain of your trained model"


What is .npy?

.npy = NumPy binary file format
Stores NumPy arrays efficiently

📦 In your case:
features.npy → all face images (ROIs)
labels.npy → corresponding labels (numbers)

👉 Think of it like:
"Raw training data stored in binary form"
'''