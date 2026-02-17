# Face Mask Detection Using Deep Learning
## Project Report Documentation

---

### **1. Introduction**

#### **1.1 Overview**
The COVID-19 pandemic has fundamentally changed the way we interact with the world. Governments and health organizations worldwide have mandated the use of face masks in public places to curb the spread of the virus. However, monitoring compliance with these regulations manually is labor-intensive and error-prone. This project, **"Face Mask Detection System"**, aims to automate this process using Artificial Intelligence and Computer Vision.

#### **1.2 Problem Statement**
Manual verification of face masks in crowded areas like airports, malls, and offices is inefficient and risky for security personnel. There is a need for a contactless, automated system that can detect whether a person is wearing a mask in real-time and provide immediate feedback.

#### **1.3 Objectives**
The primary objectives of this project are:
1.  To develop a Deep Learning model capable of distinguishing between "masked" and "unmasked" faces.
2.  To implement a real-time detection system using a standard webcam.
3.  To achieve a high level of accuracy (>95%) in detection.
4.  To create a user-friendly interface that displays the result visually (Green/Red bounding boxes).

#### **1.4 Scope**
The scope of this project is limited to detecting the presence of a face mask on human faces. It uses a Convolutional Neural Network (CNN) trained on a custom dataset. The system is designed for single and multi-face detection in real-time video streams.

---

### **2. Literature Review**

#### **2.1 Computer Vision and CNNs**
Computer Vision is a field of AI that trains computers to interpret and understand the visual world. In recent years, Convolutional Neural Networks (CNNs) have become the state-of-the-art method for image classification tasks. Unlike traditional algorithms that require manual feature extraction, CNNs automatically learn spatial hierarchies of features from input images.

#### **2.2 Existing Solutions**
Existing face mask detection systems often rely on pre-trained models like MobileNet or ResNet. While accurate, these can be computationally expensive. Our approach utilizes a custom, lightweight CNN architecture that is optimized for speed without sacrificing significant accuracy, making it suitable for deployment on devices with lower computational power.

---

### **3. Methodology**

#### **3.1 System Architecture**
The system consists of three main modules:
1.  **Data Acquisition:** Capturing face images from a live video feed.
2.  **Model Training:** Training a CNN on the collected dataset.
3.  **Real-Time Detection:** Running the trained model on live video to classify faces.

#### **3.2 Data Collection**
We gathered a custom dataset using a python script (`1_data_collector.py`) that captures frames from a webcam.
-   **Class 0 (With Mask):** Images of the user wearing various types of masks.
-   **Class 1 (Without Mask):** Images of the user with full face visibility.
The dataset is balanced to ensure the model does not become biased toward one class.

#### **3.3 Image Preprocessing**
Before feeding images into the neural network, they undergo several preprocessing steps:
-   **Grayscale Conversion:** Reduces computational complexity by converting RGB images to a single channel.
-   **Resizing:** All images are resized to a fixed dimension of **100x100 pixels** to ensure consistency.
-   **Normalization:** Pixel values (0-255) are scaled to the range **0-1**. This helps the model converge faster during training.

#### **3.4 CNN Model Architecture**
The core of the project is a Sequential CNN model built using TensorFlow/Keras. The architecture is as follows:

1.  **Convolutional Layer 1:** 32 filters, 3x3 kernel, ReLU activation. Extracts low-level features like edges.
2.  **MaxPooling Layer 1:** 2x2 pool size. Reduces spatial dimensions.
3.  **Convolutional Layer 2:** 64 filters, 3x3 kernel, ReLU activation. Extracts high-level features like shapes.
4.  **MaxPooling Layer 2:** 2x2 pool size. Further dimensionality reduction.
5.  **Flatten Layer:** Converts the 2D matrix into a 1D vector.
6.  **Dropout Layer:** Drop rate of 0.5. Prevents overfitting by randomly turning off neurons during training.
7.  **Dense Layer (Hidden):** 64 neurons, ReLU activation.
8.  **Dense Layer (Output):** 2 neurons, Softmax activation. Outputs probabilities for the two classes (Mask / No Mask).

---

### **4. Implementation Details**

#### **4.1 Technologies Used**
-   **Language:** Python 3.9
-   **Libraries:**
    -   `OpenCV`: For image processing and video capture.
    -   `TensorFlow & Keras`: For building and training the deep learning model.
    -   `NumPy`: For numerical matrix operations.
    -   `Matplotlib`: For visualizing training accuracy and loss.

#### **4.2 Code Description**
-   **`1_data_collector.py`:** Uses Haar Cascades to detect faces. If a face is found, it is cropped and saved to the respective folder when the user presses '1' or '2'.
-   **`2_train_model.py`:** Loads the dataset, splits it into training (80%) and testing (20%) sets, constructs the CNN, and trains it for 10-20 epochs. The trained model is saved as `mask_detector.model`.
-   **`3_detect_mask.py`:** Loads the trained model. It reads the video feed frame by frame, detects faces, performs preprocessing, and predicts the class. Based on the prediction, it draws a rectangle (Green/Red) around the face.

---

### **5. Results and Discussion**

#### **5.1 Performance Metrics**
The model was evaluated based on **Accuracy** and **Loss**.
-   **Training Accuracy:** Achieved ~98% after 10 epochs.
-   **Validation Accuracy:** Consistently remained above 95%, indicating good generalization.

#### **5.2 Visual Outcomes**
-   **True Positive:** The system correctly identified a person wearing a mask (Green Box).
-   **True Negative:** The system correctly identified a person NOT wearing a mask (Red Box).
-   The confidence score displayed alongside the label provides transparency regarding the model's certainty.

#### **5.3 Challenges**
-   **Lighting Conditions:** Poor lighting can affect the Haar Cascade's ability to detect faces initially.
-   **Occlusions:** Hands or other objects covering the face might occasionally confuse the model, but the `Dropout` layer helps mitigate this.

---

### **6. Conclusion**

The **Face Mask Detection System** successfully demonstrates the power of Deep Learning in solving real-world public health challenges. The system is accurate, fast, and easy to deploy. It effectively classifies faces into "Mask" and "No Mask" categories in real-time. This project not only fulfills the academic requirements but also provides a practical solution that could be extended to larger surveillance systems.

---

### **7. Future Scope**

1.  **Multi-Camera Support:** Extending the system to handle feeds from multiple IP cameras simultaneously.
2.  **Face Recognition:** integrating face recognition to identify the specific individual who is not wearing a mask.
3.  **Deployment:** Deploying the model on edge devices like Raspberry Pi for portable usage.
4.  **Mobile App:** Creating a mobile application for on-the-go detection.

---

### **8. References**
1.  Rosebrock, A. (2020). *Face Mask Detection with OpenCV and Keras*. PyImageSearch.
2.  Chollet, F. (2018). *Deep Learning with Python*. Manning Publications.
3.  TensorFlow Documentation: https://www.tensorflow.org/
4.  OpenCV Documentation: https://docs.opencv.org/
