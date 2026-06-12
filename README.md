# 🦴 Bone Fracture Detection & Classification

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.6.2-orange.svg)](https://tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-2.6.0-red.svg)](https://keras.io/)
[![CustomTkinter](https://img.shields.io/badge/UI-CustomTkinter-blueviolet)](https://github.com/TomSchimansky/CustomTkinter)

> An advanced Deep Learning and Computer Vision pipeline designed to automatically classify body parts and detect bone fractures from medical X-ray imaging.

---

## 📖 Overview

Bone fractures have historically relied entirely on human diagnostics—a process that can be time-consuming and occasionally prone to error, especially under fatigue or high caseloads. 

This project explores the integration of modern Convolutional Neural Networks (CNNs) into the medical field. By fine-tuning robust architectures like **ResNet50**, we developed a specialized, highly accurate AI assistant capable of identifying various bone fractures. This system aims to provide a reliable second opinion to medical professionals, expediting the diagnosis process and ultimately improving patient care.

## 🧠 Architecture & Algorithm

Our approach utilizes a powerful **Two-Step Pipeline**:

1. **Body Part Classification**: The input X-ray image undergoes data augmentation and preprocessing. A baseline **ResNet50** neural network first analyzes the image to accurately identify the specific bone type (Elbow, Hand, or Shoulder).
2. **Specialized Fracture Detection**: Once the anatomy is identified, the system dynamically loads a specialized, fine-tuned model specifically trained for that body part. This second model evaluates the X-ray to determine if a fracture is present (Positive) or not (Negative).

This hierarchical classification strategy leverages ResNet50's strong feature extraction capabilities while maximizing accuracy through domain-specific sub-models.

<p align="center">
  <img src="images/Architecture.png" alt="Architecture Flowchart" width="600">
</p>

## 📊 Dataset

The system was trained and evaluated on the **MURA (musculoskeletal radiographs)** dataset. The subset we utilized contains over 20,000 images across three different body parts. The data was split into Training (72%), Validation (18%), and Testing (10%).

| **Body Part** | **Normal (Negative)** | **Fractured (Positive)** | **Total Images** |
|:---:|:---:|:---:|:---:|
| **Elbow** | 3,160 | 2,236 | **5,396** |
| **Hand** | 4,330 | 1,673 | **6,003** |
| **Shoulder** | 4,496 | 4,440 | **8,936** |

---

## 🚀 Getting Started

### Prerequisites
* **Python** v3.7 or higher (v3.10 recommended)
* An IDE such as **PyCharm** or **VS Code**

### Installation

1. **Clone the repository** (if you haven't already):
   ```bash
   git clone https://github.com/Suubbbhhash/Bone_Fracture_Detection.git
   cd Bone_Fracture_Detection
   ```

2. **Install the required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *Core dependencies include: `tensorflow`, `keras`, `customtkinter`, `numpy`, `pandas`, `Pillow`, `matplotlib`, `scikit-learn`.*

3. **Run the Application**:
   You can launch the GUI by running the main python script or using the provided batch file:
   ```bash
   python mainGUI.py
   ```
   *(Or simply double click `run_gui.bat` on Windows)*

---

## 💻 Graphical User Interface (GUI)

We built a sleek, modern, and intuitive dark-mode interface using CustomTkinter to make the prediction process accessible to anyone.

### Main Dashboard
<img src="images/GUI/main.png" width="600" alt="Main GUI">

### Information & Rules
<img src="images/GUI/Rules.png" width="600" alt="Rules GUI">

### Live Prediction Examples
*Demonstrating the model distinguishing between a Normal X-Ray and a Fractured X-Ray:*

<p align="center">
  <img src="images/GUI/normal.png" width="400" alt="Normal Prediction"> 
  <img src="images/GUI/fractured.png" width="400" alt="Fractured Prediction">
</p>

---

## 📈 Training Results & Performance

### 1. Body Part Classification Model
<p align="center">
  <img src="plots/BodyPartAcc.png" width="400" alt="Body Part Accuracy"> 
  <img src="plots/BodyPartLoss.png" width="400" alt="Body Part Loss">
</p>

### 2. Specialized Fracture Models

#### Elbow
<p align="center">
  <img src="plots/FractureDetection/Elbow/_Accuracy.jpeg" width="400"> 
  <img src="plots/FractureDetection/Elbow/_Loss.jpeg" width="400">
</p>

#### Hand
<p align="center">
  <img src="plots/FractureDetection/Hand/_Accuracy.jpeg" width="400"> 
  <img src="plots/FractureDetection/Hand/_Loss.jpeg" width="400">
</p>

#### Shoulder
<p align="center">
  <img src="plots/FractureDetection/Shoulder/_Accuracy.jpeg" width="400"> 
  <img src="plots/FractureDetection/Shoulder/_Loss.jpeg" width="400">
</p>

---
*Disclaimer: This project is for research and educational purposes. It is not intended to replace professional medical advice, diagnosis, or treatment.*
