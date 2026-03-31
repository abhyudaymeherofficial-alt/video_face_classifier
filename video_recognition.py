import os
import cv2 as cv
import numpy as np


people=[]
DIR= r"D:\pythontrail1\images\video_recognizer_face"

for i in os.listdir(DIR):
    people.append(i)
print(people)

haar_cascade=cv.CascadeClassifier("haar_face.xml")
# features = np.load('features.npy', allow_pickle=True)
# labels = np.load('labels.npy')

def rescaleFrame(frame,scale=0.2):
    width=int(frame.shape[1]*scale)
    height=int(frame.shape[0]*scale)
    dimension=(width,height)
    return cv.resize(frame,dimension,interpolation=cv.INTER_AREA)


face_recognizer = cv.face.LBPHFaceRecognizer_create()
face_recognizer.read('face_trained.yml')

capture=cv.VideoCapture("D:/pythontrail1/images/video_recognizer_face/macron/gettyimages-1475846910-640_adpp.mp4")

while True:
    isTrue, frame = capture.read()
    if not isTrue or frame is None:
        break
    frame_resized = cv.resize(frame, (300, 300))
    grey = cv.cvtColor(frame_resized, cv.COLOR_BGR2GRAY)
    faces_rect = haar_cascade.detectMultiScale(grey, scaleFactor=1.2, minNeighbors=6)
    for (x, y, w, h) in faces_rect:
        faces_roi = grey[y:y + h, x:x + w]

        label, confidence = face_recognizer.predict(faces_roi)
        print(f'Label = {people[label]} with a confidence of {confidence}')

        if confidence < 113:
            cv.putText(frame_resized, str(people[label]), (x, y),
                       cv.FONT_HERSHEY_COMPLEX, 1.0, (0, 255, 0), 3)
        else:
            cv.putText(frame_resized, "Unknown", (x, y),
                       cv.FONT_HERSHEY_COMPLEX, 1.0, (0, 0, 255), 3)
        cv.rectangle(frame_resized, (x, y), (x + w, y + h), (0, 255, 0), thickness=2)
    cv.imshow('Detected Face', frame_resized)
    if cv.waitKey(20) & 0xFF == ord('d'):
        break

capture.release()
cv.destroyAllWindows()