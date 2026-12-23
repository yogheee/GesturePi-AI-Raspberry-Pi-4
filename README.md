
# Real-Time Gesture Recognition Using Machine Learning

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-27338e?style=for-the-badge&logo=opencv&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge)
![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-C51A4A?style=for-the-badge&logo=raspberrypi&logoColor=white)

## 📌 Project Overview

An intelligent, camera-based real-time hand gesture recognition system that integrates Machine Learning, Computer Vision, and Embedded Systems to identify human hand gestures and convert them into meaningful text.

The system utilizes a webcam, Raspberry Pi 4, MediaPipe hand landmark detection, and a trained machine learning model to enable contactless human-computer interaction.

The project aims to contribute towards accessible communication technologies for individuals with hearing and speech impairments.

## ✨ Key Features

- Real-time hand gesture recognition
- Automatic hand detection and tracking
- Hand landmark and feature extraction
- Machine learning-based gesture classification
- Live prediction and confidence score display
- Raspberry Pi 4-based embedded processing
- Contactless human-computer interaction
- Low-cost and portable hardware architecture

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| OpenCV | Real-time video processing |
| MediaPipe | Hand detection and landmark tracking |
| TensorFlow | Machine learning model development |
| CNN / ANN | Gesture classification |
| NumPy | Numerical computations |
| Jupyter Notebook | Model development and testing |
| Raspberry Pi 4 | Embedded processing |

## ⚙️ System Architecture

```mermaid
flowchart TD
    A[Human Hand Gesture] --> B[Webcam Input]
    B --> C[Image Acquisition]
    C --> D[Image Preprocessing]
    D --> E[Hand Detection and Tracking]
    E --> F[Feature Extraction]
    F --> G[Machine Learning Model]
    G --> H[Gesture Classification]
    H --> I[Text Output and Confidence Score]
```

## 🔧 Hardware Requirements

| Component | Specification |
|---|---|
| Processing Unit | Raspberry Pi 4 |
| Camera | USB Webcam |
| Power Supply | 5V, 3A |
| Display | Laptop / Monitor |
| Storage | MicroSD Card |

## 🧠 Working Principle

1. The webcam continuously captures live video frames.
2. OpenCV processes and prepares the captured frames.
3. MediaPipe detects the hand and identifies important hand landmarks.
4. Relevant features are extracted from the detected hand.
5. The trained machine learning model classifies the gesture.
6. The predicted gesture and confidence score are displayed in real time.

## 🚀 Getting Started

### Prerequisites

- Python
- Web camera
- Compatible computing device or Raspberry Pi 4
- Trained gesture recognition model

### Install Dependencies

```bash
pip install opencv-python mediapipe tensorflow numpy
```

Connect the webcam, configure the trained model path and execute the gesture recognition Python script included in the repository.

Package compatibility may depend on the Python version and Raspberry Pi operating system.

## 📊 Results

The developed prototype demonstrates real-time hand landmark detection, gesture classification, and prediction display.

| Parameter | Demonstrated Output |
|---|---|
| Input | Live webcam feed |
| Detection | Hand landmark tracking |
| Example Gesture | Victory |
| Example Prediction Confidence | 57.1% |
| Output | Text-based gesture prediction |

The confidence score represents an individual demonstration, not the overall model accuracy.

## 🌐 Applications

- Assistive communication systems
- Sign language recognition research
- Human-computer interaction
- Touchless device control
- Robotics and automation
- Smart home applications
- Interactive education
- Embedded AI applications

## 📈 Future Enhancements

- Recognition of dynamic and continuous gestures
- Text-to-speech integration
- Facial expression recognition
- Expanded sign language vocabulary
- Improved model accuracy and processing speed
- TensorFlow Lite optimization for edge devices
- Mobile application integration
- IoT and smart device integration

## 🌱 Sustainable Development Goals

- SDG 3 — Good Health and Well-Being
- SDG 4 — Quality Education
- SDG 9 — Industry, Innovation and Infrastructure
- SDG 10 — Reduced Inequalities

## 👥 Project Contributors

- Yogesh C L
- Sanjana M
- Shreya B
- Umesh Lamani

**Project Guide:** Dr. Mahantesh P Mattada  
Associate Professor, Department of ECE

## 🎓 Academic Information

**Department:** Electronics and Communication Engineering  
**Institution:** PES Institute of Technology and Management, Shivamogga  
**University:** Visvesvaraya Technological University, Belagavi  
**Batch:** 2023–2027

## 🔗 Connect with Me

**Yogesh C L**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/yogesh-cl)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/yogheee)
[![Portfolio](https://img.shields.io/badge/Portfolio-FFB800?style=for-the-badge&logo=googlechrome&logoColor=white)](https://yogiportfolio.lovable.app/)

---

⭐ If you find this project interesting, consider giving this repository a star!

**Bridging communication gaps through Machine Learning, Computer Vision and Embedded Intelligence.**
