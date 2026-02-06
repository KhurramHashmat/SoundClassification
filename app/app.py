import streamlit as st
import librosa
import numpy as np
import keras
import pickle
import os
import datetime
import pandas as pd

# --- CONFIGURATION & FOLDERS ---
UPLOAD_DIR = "uploads"
LOG_FILE = "logs/query_log.csv"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs("logs", exist_ok=True)

if not os.path.exists(LOG_FILE):
    df = pd.DataFrame(columns=["Timestamp", "Filename", "Prediction", "Confidence", "Correct"])
    df.to_csv(LOG_FILE, index=False)

# 1. LOAD ASSETS
@st.cache_resource
def load_assets():
    model = keras.models.load_model('model/urban_ear_model.keras')
    with open('model/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    return model, le

model, le = load_assets()

# 2. THE MISSING FUNCTION: extract_features
def extract_features(audio, sr):
    """
    This must match your preprocess.py logic exactly!
    """
    # Extract MFCCs
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    # Average them across the time axis
    mfccs_scaled = np.mean(mfccs.T, axis=0)
    # Reshape for CNN: (1, 40, 1) -> [Batch, Features, Channels]
    return mfccs_scaled.reshape(1, 40, 1)

# --- UI & LOGIC ---
st.title("🔊 UrbanEar: Sound Classifier + Logger")

uploaded_file = st.file_uploader("Upload an Urban Sound", type=["wav", "mp3"])

if uploaded_file is not None:
    # Save file for future retraining
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = os.path.join(UPLOAD_DIR, f"{timestamp}_{uploaded_file.name}")
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    st.audio(uploaded_file)
    
    if st.button("Classify Sound"):
        with st.spinner("Processing..."):
            # Load audio
            audio, sr = librosa.load(uploaded_file, res_type='kaiser_fast')
            
            # PREPROCESS using our function
            features = extract_features(audio, sr)
            
            # PREDICT
            prediction_logits = model.predict(features)
            pred_idx = np.argmax(prediction_logits)
            label = le.inverse_transform([pred_idx])[0]
            conf = np.max(prediction_logits) * 100
            
            st.success(f"Result: {label} ({conf:.2f}%)")

            # LOG TO CSV
            new_log = pd.DataFrame([{
                "Timestamp": timestamp,
                "Filename": uploaded_file.name,
                "Prediction": label,
                "Confidence": conf,
                "Correct": "Pending"
            }])
            log_df = pd.read_csv(LOG_FILE)
            log_df = pd.concat([log_df, new_log], ignore_index=True)
            log_df.to_csv(LOG_FILE, index=False)