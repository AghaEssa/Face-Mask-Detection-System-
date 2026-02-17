# Face Mask Detection System 😷

## 📌 Project Overview
The **Face Mask Detection System** is a real-time computer vision application that detects whether a person is wearing a face mask or not. This project uses Deep Learning (CNN) to analyze facial features and classify them into two categories: **"With Mask"** and **"Without Mask"**.

The system is built using **Python**, **OpenCV**, and **TensorFlow/Keras**. It is designed to be lightweight and accurate, suitable for monitoring public safety compliance.

## 🚀 Features
-   **Real-Time Detection:** Works with any standard webcam.
-   **Custom Attributes:** Can trigger alerts (visual feedback) based on mask status.
-   **Visual Feedback:**
    -   🟢 **Green Box:** Mask Detected (Safe)
    -   🔴 **Red Box:** No Mask Detected (Warning)
-   **Confidence Score:** Displays the probability of the prediction.

## 🛠 Tech Stack
-   **Programming Language:** Python 3.x
-   **Computer Vision:** OpenCV
-   **Deep Learning:** TensorFlow & Keras
-   **Data Manipulation:** NumPy
-   **Visualization:** Matplotlib

## 📂 Project Structure
```
FaceMaskDetection/
├── dataset/                # Generated dataset (created by running script 1)
│   ├── with_mask/
│   └── without_mask/
├── 1_data_collector.py     # Script to capture data from webcam
├── 2_train_model.py        # Script to train the Neural Network
├── 3_detect_mask.py        # Main script for real-time detection
├── haarcascade_...xml      # Face detection algorithm (auto-loaded)
└── requirements.txt        # List of dependencies
```

## ⚙️ How It Works
1.  **Data Collection:** We capture identifying facial images using a webcam to build a custom dataset.
2.  **Preprocessing:** Images are converted to grayscale and resized to 100x100 pixels.
3.  **Training:** A Convolutional Neural Network (CNN) learns to distinguish between masked and unmasked faces.
4.  **Detection:** The model runs live on the webcam feed, detecting faces and predicting the mask status.

