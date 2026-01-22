# Real-Time Sign Language Detection using CNN

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)](https://opencv.org/)

A Computer Vision project that detects American Sign Language (ASL) characters in real-time using a custom Convolutional Neural Network (CNN). This system captures video from a webcam, processes the frames, and predicts the sign being performed with high accuracy.

## 📌 Features
- **Real-Time Detection**: Instantly recognizes hand signs via webcam feed.
- **Custom CNN Architecture**: Built from scratch using TensorFlow/Keras with Conv2D, MaxPooling, and Dropout layers.
- **Data Augmentation**: Uses `ImageDataGenerator` for robust training.
- **Live Confidence Score**: Displays the predicted label and probability on screen.

## 🛠️ Tech Stack
- **Languages**: Python
- **Libraries**: TensorFlow, Keras, OpenCV, NumPy
- **Tools**: Matplotlib (for visualization), Split-Folders

## 📂 Project Structure
```
├── aslsigndataset/          # Dataset directory (cloned)
├── collectdata.py           # Script to capture custom training data
├── realtimedetection.py     # Main script for real-time inference
├── train.py                 # Script to build and train the CNN model
├── requirements.txt         # Project dependencies
├── signlanguagedetectionmodel48x48.json      # Saved Model Architecture
└── signlanguagedetectionmodel48x48.weights.h5 # Saved Model Weights
```

## 🚀 Installation

1.  **Clone the repository** (if you haven't already):
    ```bash
    git clone https://github.com/yourusername/Sign-Language-Detection-CNN.git
    cd Sign-Language-Detection-CNN
    ```

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 🚦 Usage

### 1. Training the Model
To train the CNN model on the dataset:
```bash
python train.py
```
*This will train the model for 20 epochs (default) and save the weights as `signlanguagedetectionmodel48x48.weights.h5`.*

### 2. Real-Time Detection
To start the detection system:
```bash
python realtimedetection.py
```
*   A window will open showing your webcam feed.
*   Place your hand in the **blue region of interest (ROI)**.
*   The system will predict the sign (A, M, N, S, T, or blank).
*   **Press 'Esc'** to exit.

## 🧠 Model Architecture
The model is a Sequential CNN with the following structure:
1.  **Convolutional Layers**: 4 blocks of `Conv2D` (filters: 128, 256, 512, 512) + `MaxPooling2D` + `Dropout`.
2.  **Flatten Layer**: Converts 2D feature maps to 1D vectors.
3.  **Fully Connected Layers**: Dense layers with ReLU activation and Dropout for regularization.
4.  **Output Layer**: Softmax activation for 6-class classification.

## 📊 Performance
- **Training Accuracy**: ~98% (after 20 epochs)
- **Validation Accuracy**: ~95%
- *Check `Logs/` directory for TensorBoard visualization.*

## 🔮 Future Improvements
- [ ] Add more ASL classes (B, C, D, etc.).
- [ ] Implement MobileNetV2 for faster inference on edge devices.
- [ ] Create a web interface using Streamlit or Flask.

## 🤝 Contributing
Contributions are welcome! Please open an issue or submit a pull request.

## 📄 License
This project is licensed under the MIT License.
