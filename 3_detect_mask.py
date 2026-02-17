import cv2
import numpy as np
import tensorflow as tf

# Load the trained model
print("Loading Model...")
try:
    model = tf.keras.models.load_model('mask_detector.model.keras')
except:
    print("Error: Model not found. Please run 2_train_model.py first!")
    exit()

# Load Haarcascade
face_clsfr = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Category Map: 0=Mask, 1=No Mask
labels_dict = {0:'MASK', 1:'NO MASK'}
color_dict = {0:(0, 255, 0), 1:(0, 0, 255)} # Green for Mask, Red for No Mask

cap = cv2.VideoCapture(0)

print("-------------------------------------------------------")
print("Starting Detection... Press 'q' to Quit")
print("-------------------------------------------------------")

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_clsfr.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # Preprocess face for Model
        face_img = gray[y:y+h, x:x+w]
        resized = cv2.resize(face_img, (100, 100))
        normalized = resized / 255.0
        reshaped = np.reshape(normalized, (1, 100, 100, 1))
        
        # Predict
        result = model.predict(reshaped)
        label = np.argmax(result, axis=1)[0] # 0 or 1
        confidence = np.max(result) * 100
        
        # Draw Rectangle and Text
        cv2.rectangle(frame, (x, y), (x+w, y+h), color_dict[label], 2)
        cv2.rectangle(frame, (x, y-40), (x+w, y), color_dict[label], -1)
        
        text = f"{labels_dict[label]}: {confidence:.1f}%"
        cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow('Face Mask Detection', frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
