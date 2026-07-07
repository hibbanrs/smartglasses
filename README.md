# 🕶️ SmartGlasses iOS App

## 📖 About The Project
**SmartGlasses** is an iOS application developed to assist visually impaired individuals through advanced computer vision. This project serves as the mobile interface and processing unit for a broader smart glasses ecosystem.

By leveraging real-time object detection models (YOLO converted to CoreML), the application actively scans the environment to detect vehicles and other critical obstacles. It processes camera feeds with low latency and provides immediate bounding box overlays and distance estimations, ensuring a safer navigational experience for the user. 

## ✨ Key Features
* **Real-Time Object Detection:** Utilizes optimized machine learning models (`.mlpackage`) to detect vehicles and obstacles instantly.
* **On-Device Inference (CoreML):** ML models run entirely on-device via Apple's CoreML framework, ensuring data privacy and offline capabilities without relying on constant internet connectivity.
* **Dynamic UI Overlay:** Features a custom SwiftUI `BoundingBoxOverlay` that accurately maps detection boxes and distance calculations directly onto the live camera feed.
* **Assistive Technology Focus:** Designed specifically with accessibility in mind, providing critical environmental context for visually impaired users.

## 🛠️ Built With
* **Language:** Swift
* **UI Framework:** SwiftUI
* **Machine Learning:** CoreML, Vision Framework
* **IDE:** Xcode
* **Model Training Base:** YOLO (You Only Look Once)

## 🚀 Getting Started
To run this project locally on your iOS device or simulator, follow these steps.

### Prerequisites
* Mac computer running macOS.
* Xcode 15 or newer installed.
* An iOS device running iOS 16.0+ (Testing real-time camera features requires a physical device; simulators cannot access the camera).

### Installation
1. Clone the repository
   ```sh
   git clone [https://github.com/your_username/SmartGlasses.git](https://github.com/your_username/SmartGlasses.git)
