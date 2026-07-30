import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)

# Load Model
@st.cache_resource
def load_model():
    return MobileNetV2(weights="imagenet")

model = load_model()

# Page Configuration
st.set_page_config(
    page_title="AI Image Recognition",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Image Recognition")
st.write("Upload an image and let AI identify the object.")

# File Upload
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Display Image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess
    img = image.resize((224, 224))
    img = np.array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)

    # Prediction
    prediction = model.predict(img, verbose=0)
    results = decode_predictions(prediction, top=5)[0]

    # Best Prediction
    best = results[0]

    st.success(
        f"Prediction: {best[1].replace('_',' ').title()}"
    )

    st.write(f"**Confidence:** {best[2]*100:.2f}%")

    st.subheader("Top 5 Predictions")

    data = []

    for _, label, prob in results:
        data.append({
            "Class": label.replace("_", " ").title(),
            "Confidence (%)": round(prob * 100, 2)
        })

    df = pd.DataFrame(data)

    st.table(df)

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Results",
        data=csv,
        file_name="prediction_results.csv",
        mime="text/csv"
    )

else:
    st.info("Please upload a JPG, JPEG or PNG image.")