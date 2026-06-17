import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import json
import pyttsx3 
import cv2
import av
import time
import os

from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode

# --- Configuration ---
MODEL_PATH = 'gesture_classifier_model.h5'
LABELS_PATH = 'gesture_labels.json'
IMAGE_SIZE = (64, 64) 

# --- Initialize Text-to-Speech Engine ---
@st.cache_resource
def load_tts_engine():
    try:
        engine = pyttsx3.init()
        return engine
    except Exception as e:
        # Fallback to Mock Engine if pyttsx3 throws an error (common in web environments)
        st.warning(f"Warning: pyttsx3 failed to initialize ({e}). Using mock engine for console output.")
        class MockTTSEngine:
            def say(self, text):
                print(f"TTS Output: '{text.strip().replace('_', ' ').upper()}'")
            def runAndWait(self):
                pass
        return MockTTSEngine()

tts_engine = load_tts_engine()

# --- Load Model and Labels ---
@st.cache_resource
def load_model_and_labels():
    try:
        model = load_model(MODEL_PATH)
        with open(LABELS_PATH, 'r') as f:
            labels = json.load(f) 
        return model, labels
    except FileNotFoundError:
        st.error(f"Error: Model or labels file not found. Please ensure '{MODEL_PATH}' and '{LABELS_PATH}' exist. Have you run `train_model.py`?")
        st.stop()
    except Exception as e:
        st.error(f"An error occurred loading the model/labels: {e}")
        st.stop()

model, CLASSIFICATION_LABELS = load_model_and_labels()

# --- Prediction and Preprocessing Functions ---

def preprocess_frame(frame_np):
    # Ensures the input frame is compatible with the model (64x64x3 RGB)
    resized_frame = cv2.resize(frame_np, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    input_data = resized_frame / 255.0
    input_data = np.expand_dims(input_data, axis=0)
    return input_data

def predict_gesture_from_frame(frame_np):
    processed_image = preprocess_frame(frame_np)
    predictions = model.predict(processed_image, verbose=0)
    predicted_class_idx = np.argmax(predictions, axis=1)[0]
    predicted_label = CLASSIFICATION_LABELS[predicted_class_idx]
    confidence = predictions[0][predicted_class_idx]
    return predicted_label, confidence

def speak_text(text):
    # Note: runAndWait() is typically blocking, but is necessary for pyttsx3 to speak.
    tts_engine.say(text)
    tts_engine.runAndWait()


# --- Video Processor Class for Real-Time Prediction ---
class VideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.last_spoken_text = "..."
        self.last_spoken_time = 0
        self.speak_delay = 2.0 # Time interval between speaking the same word
        self.current_prediction = "Waiting"
        self.current_confidence = 0.0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        frame_np = frame.to_ndarray(format="rgb24")
        
        # 1. Prediction
        predicted_gesture, confidence = predict_gesture_from_frame(frame_np)

        self.current_prediction = predicted_gesture.replace('_', ' ').title()
        self.current_confidence = confidence

        # 2. TTS logic
        CONFIDENCE_THRESHOLD = 0.85 
        current_time = time.time()
        speak_text_to_say = predicted_gesture.replace('_', ' ').strip()
        
        if confidence > CONFIDENCE_THRESHOLD:
            # Check if the word is new OR if the same word hasn't been spoken recently
            if speak_text_to_say != self.last_spoken_text.strip().replace('_', ' ') and (current_time - self.last_spoken_time > self.speak_delay):
                # Execute TTS
                speak_text(speak_text_to_say) 
                
                self.last_spoken_text = speak_text_to_say
                self.last_spoken_time = current_time
        
        # 3. Display result on the frame (overlay)
        # Display Prediction (Top left)
        cv2.putText(frame_np, 
                    f"{self.current_prediction}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if confidence > 0.8 else (255, 255, 0), 2, cv2.LINE_AA)
        
        # Display Confidence (Top left)
        cv2.putText(frame_np, 
                    f"Conf: {confidence*100:.1f}%",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

        # Convert NumPy array back to av.VideoFrame for display
        return av.VideoFrame.from_ndarray(frame_np, format="rgb24")


# --- Streamlit Application Layout & Theme ---

# Inject custom CSS for an eye-catching gradient background and modern UI (Deep Indigo/Teal Tech Theme)
st.markdown("""
<style>
    /* Main body background: Deep Indigo/Dark Teal Gradient */
    .stApp {
        background: linear-gradient(135deg, #1A1A2E 0%, #004D40 100%); 
        color: #f0f8ff; /* Light text color */
    }

    /* Primary Container Styling (for the two columns area) */
    .main .block-container {
        padding-top: 3rem;
        padding-bottom: 3rem;
    }
    
    /* Header Styling */
    h1 {
        color: #66FCF1; /* Bright Cyan/Teal for maximum impact */
        text-align: center;
        font-weight: 800;
        margin-bottom: 0.5rem;
        letter-spacing: 1.5px;
        text-shadow: 0 0 10px rgba(102, 252, 241, 0.5); /* Soft glow effect */
    }

    h3 {
        color: #66FCF1; /* Bright Teal for section titles */
        border-bottom: 2px solid #1f4068;
        padding-bottom: 5px;
        margin-top: 1.5rem;
    }

    /* Box for Current Prediction (Floating White Card) */
    .prediction-box {
        border-radius: 15px;
        padding: 30px;
        margin-top: 25px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5); /* Stronger shadow for depth */
        text-align: center;
        background-color: #ffffff; /* Pure white interior */
        color: #1a1a2e;
        border: 4px solid #00bfff; /* Bright blue accent border */
        min-height: 180px;
        transition: transform 0.3s ease;
    }
    .prediction-box:hover {
        transform: translateY(-5px); 
        box-shadow: 0 15px 40px rgba(0, 0, 0, 0.6);
    }

    /* Text for Detected Gesture */
    .prediction-text {
        font-size: 3.5rem; 
        font-weight: 900;
        color: #007bff; /* Primary blue for result */
        margin: 0;
        line-height: 1.1;
    }
    
    /* Spoken Translation Box (Success Indicator - Teal) */
    .spoken-output-container {
        margin-top: 35px;
        padding: 20px;
        border-radius: 15px;
        background-color: #1A535C; /* Darker accent teal */
        border: 1px solid #66FCF1; /* Bright border */
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
    }

    /* Text for Spoken Translation */
    .spoken-text {
        font-size: 1.7rem;
        color: #f0f8ff; /* White text for contrast */
        font-weight: 700;
    }
    
    /* Instructions Box (Darker Accent) */
    .instruction-box {
        background-color: #1f4068; 
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 20px;
        border-left: 5px solid #66FCF1; /* Bright Teal accent */
        font-size: 1rem;
        color: #e0f7fa;
    }

    /* Sidebar Styling - Dark contrast */
    .css-1d391kg {
        background-color: #162447; 
        color: #f0f8ff;
        border-right: 1px solid #3e6d97;
    }
    .stSuccess {
        background-color: #1A535C !important; 
        color: #66FCF1 !important;
        border-left: 5px solid #66FCF1 !important;
    }
    /* Fixing the issue where Streamlit's default background overrides the body gradient */
    section.main {
        background-color: transparent !important;
    }
    
</style>
""", unsafe_allow_html=True)

st.set_page_config(layout="centered", page_title="AI-Powered ISL Hand Gesture Translator")
st.title("AI-Powered ISL Hand Gesture Translator")
st.subheader("Bridging Communication Gaps with Deep Learning")

# --- Instructions ---
st.markdown(f"""
<div class="instruction-box">
    **System Status:** Ready to interpret.
    <br>
    **Trained Signs:** {', '.join(g.replace('_', ' ') for g in CLASSIFICATION_LABELS)}
    <br>
    **Action:** Perform your chosen ISL sign clearly in the center of the camera view. (Confidence threshold: 85%)
</div>
""", unsafe_allow_html=True)


# --- Main Application Column ---
col1, col2 = st.columns([2, 1])

with col1:
    st.write("### Live Camera Feed")
    webrtc_ctx = webrtc_streamer(
        key="gesture_detector",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        video_processor_factory=VideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

with col2:
    st.write("### Translation Output")
    
    # Placeholder for dynamic output
    prediction_placeholder = st.empty()
    spoken_placeholder = st.empty()

    if webrtc_ctx.state.playing:
        st.success("Webcam Active and AI Running...")
        
        # --- Dynamic Output Loop ---
        while webrtc_ctx.video_processor:
            processor = webrtc_ctx.video_processor

            # 1. Update Prediction Box
            prediction_placeholder.markdown(f"""
            <div class="prediction-box">
                <p style="font-size: 1rem; color: #6c757d; margin-bottom: 5px;">DETECTED GESTURE</p>
                <p class="prediction-text">{processor.current_prediction}</p>
                <p style="font-size: 1rem; color: #6c757d; margin-top: 10px;">Confidence: {processor.current_confidence*100:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)

            # 2. Update Spoken Box
            spoken_placeholder.markdown(f"""
            <div class="spoken-output-container">
                <p style="font-size: 1rem; color: #f0f8ff; margin: 0; font-weight: 600;">LAST SPOKEN OUTPUT (for Hearing User):</p>
                <p class="spoken-text">{processor.last_spoken_text.title()}</p>
            </div>
            """, unsafe_allow_html=True)

            time.sleep(0.1) # Small delay to prevent tight loop
    
    else:
        st.info("Click 'Start' on the video feed to begin detection.")

st.sidebar.header("About This Project")
st.sidebar.info(
    "This is an AI-powered ISL Hand Gesture Translator. "
    "It uses a custom-trained TensorFlow model to classify hand gestures "
    "from a live webcam feed and converts the prediction into spoken text. "
    "Developed using Computer Vision (CNN) and Streamlit for accessibility."
)
st.markdown("---")
st.caption("Final project interface is designed for high-contrast, real-time feedback.")
