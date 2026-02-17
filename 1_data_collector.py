import cv2
import numpy as np
import os

# Create datasets directory
if not os.path.exists('dataset'):
    os.makedirs('dataset')
if not os.path.exists('dataset/with_mask'):
    os.makedirs('dataset/with_mask')
if not os.path.exists('dataset/without_mask'):
    os.makedirs('dataset/without_mask')

# Load Haarcascade for face detection
face_clsfr = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)

print("-------------------------------------------------------")
print("Press '1' to save face WITH MASK")
print("Press '2' to save face WITHOUT MASK")
print("Press 'q' to Quit")
print("-------------------------------------------------------")

mask_count = 0
no_mask_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to open webcam")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_clsfr.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # Save info text
        cv2.putText(frame, f"Mask: {mask_count} | No Mask: {no_mask_count}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow('Data Collector', frame)
    
    key = cv2.waitKey(1)
    
    # Save Logic
    if len(faces) > 0:
        (x, y, w, h) = faces[0]
        face_img = frame[y:y+h, x:x+w]
        
        if key == ord('1'): # Save With Mask
            img_name = f"dataset/with_mask/img_{mask_count}.jpg"
            cv2.imwrite(img_name, face_img)
            print(f"Saved With Mask: {img_name}")
            mask_count += 1
            
        elif key == ord('2'): # Save Without Mask
            img_name = f"dataset/without_mask/img_{no_mask_count}.jpg"
            cv2.imwrite(img_name, face_img)
            print(f"Saved Without Mask: {img_name}")
            no_mask_count += 1

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
