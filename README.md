# 🔊 UrbanEar: AI Sound Classifier

UrbanEar is a deep learning web application that classifies urban environmental sounds (like sirens, dog barking, and drilling) using a **1D Convolutional Neural Network (CNN)**. 

The project features a full **CI/CD pipeline** deployed via Docker on Azure, with integrated data logging for continuous model improvement.

---

## 🚀 Features
* **Real-time Classification:** Upload `.wav` or `.mp3` files to identify 10 types of urban sounds.
* **1D CNN Architecture:** Optimized for MFCC (Mel-frequency cepstral coefficients) feature analysis.
* **Persistent Logging:** Automatically saves user uploads and query results for future retraining.
* **Cloud Native:** Containerized with Docker and deployed on Azure App Service.
* **Automated Deployment:** CI/CD pipeline via GitHub Actions.

## 🛠️ Tech Stack
* **Frontend:** Streamlit
* **Deep Learning:** Keras 3 (TensorFlow Backend)
* **Audio Processing:** Librosa
* **DevOps:** Docker, GitHub Actions, Azure Container Registry (ACR)
* **Storage:** Azure File Share (Persistent Volumes)

## 📁 Project Structure
```text
UrbanEar/
├── app/
│   └── app.py            # Streamlit Web Application
├── model/
│   ├── urban_ear_model.keras  # Trained 1D CNN
│   └── label_encoder.pkl      # Label mapping object
├── uploads/              # (Persistent) User-uploaded audio
├── logs/                 # (Persistent) Query history CSV
├── Dockerfile            # Containerization instructions
├── train.py              # Model training script
└── preprocess.py         # Feature extraction logic
⚙️ Local Setup
Clone the repo:

Bash
git clone [https://github.com/YOUR_USERNAME/UrbanEar.git](https://github.com/YOUR_USERNAME/UrbanEar.git)
cd UrbanEar
Install dependencies:

Bash
pip install -r requirements.txt
Run the app:

Bash
streamlit run app/app.py
📈 Model Performance
The current model achieves ~91% Validation Accuracy on the UrbanSound8K dataset using a 1D CNN architecture.
