import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Brain Tumor Detector", page_icon="🧠", layout="centered")

st.title("🧠 Brain Tumor MRI Detection")
st.write("Upload an axial brain MRI scan to predict whether a tumor is present and classify its type.")

# 1. Load the trained model once into memory
@st.cache_resource
def load_trained_model():
    return tf.keras.models.load_model("models/tumor_detector_model.keras")

model = load_trained_model()

# 2. Class names strictly matching folder alphabetical ordering
CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

# 3. File uploader widget
uploaded_file = st.file_uploader("Select an MRI image file", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded scan
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded MRI Scan", width="stretch")

    if st.button("Analyze Scan", type="primary"):
        with st.spinner("Classifying MRI scan..."):
            # Resize image to match model input (224x224) and add batch dimension
            resized_img = image.resize((224, 224))
            img_array = np.array(resized_img, dtype=np.float32)
            img_batch = np.expand_dims(img_array, axis=0)  # Shape: (1, 224, 224, 3)

            # Generate prediction probabilities
            predictions = model.predict(img_batch)[0]
            top_idx = int(np.argmax(predictions))
            predicted_label = CLASS_NAMES[top_idx]
            confidence = float(predictions[top_idx]) * 100

            st.divider()

            # Output classification card
            if predicted_label == "No Tumor":
                st.success(f"### Result: **{predicted_label}** ({confidence:.2f}% confidence)")
            else:
                st.error(f"### Result: **{predicted_label} Tumor Detected** ({confidence:.2f}% confidence)")

            # Visual breakdown across all 4 classes
            st.write("#### Confidence Breakdown:")
            for name, score in zip(CLASS_NAMES, predictions):
                st.progress(float(score), text=f"{name}: {score * 100:.1f}%")