import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
import time
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)

st.set_page_config(
    page_title="AI Image Recognition System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

.main{
background:#f5f7fb;
}

.stButton>button{
background:#0066ff;
color:white;
border-radius:10px;
font-size:17px;
height:45px;
width:100%;
}

.footer{
text-align:center;
padding:20px;
color:gray;
}

</style>
""",unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return MobileNetV2(weights="imagenet")

model=load_model()
st.sidebar.title("🤖 AI Image Recognition")

st.sidebar.markdown("---")

st.sidebar.success("Deep Learning Image Classifier")

st.sidebar.write("Model : MobileNetV2")
st.sidebar.write("Dataset : ImageNet")
st.sidebar.write("Classes : 1000")
st.sidebar.write("Framework : TensorFlow")
st.sidebar.write("Input Size : 224 x 224")

st.sidebar.markdown("---")

st.sidebar.info("""
Upload an image and let AI identify
objects using Deep Learning.
""")

st.title("🤖 AI Image Recognition System")

st.write("""
Upload any JPG, JPEG or PNG image.

The AI predicts the **Top 5 possible objects**
along with confidence scores.
""")

st.markdown("---")

uploaded_file=st.file_uploader(
"📁 Upload Image",
type=["jpg","jpeg","png"]
)
if uploaded_file is not None:

    image=Image.open(uploaded_file).convert("RGB")

    col1,col2=st.columns(2)

    with col1:

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

    img=image.resize((224,224))
    img=np.array(img)
    img=np.expand_dims(img,axis=0)
    img=preprocess_input(img)

    start=time.time()

    prediction=model.predict(img)

    elapsed=time.time()-start

    decoded=decode_predictions(prediction,top=5)[0]

    best=decoded[0]

    with col2:

        st.success(
            f"Prediction : {best[1].replace('_',' ').title()}"
        )

        st.metric(
            "Confidence",
            f"{best[2]*100:.2f}%"
        )

        st.metric(
            "Prediction Time",
            f"{elapsed:.3f} sec"
        )

    st.markdown("---")
        # ==========================================
    # Top 5 Predictions
    # ==========================================

    st.subheader("📋 Top 5 Predictions")

    data = []

    for _, label, prob in decoded:
        data.append({
            "Class": label.replace("_", " ").title(),
            "Confidence (%)": round(prob * 100, 2)
        })

    df = pd.DataFrame(data)

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # ==========================================
    # Confidence Progress Bars
    # ==========================================

    st.subheader("📈 Confidence Levels")

    for _, row in df.iterrows():

        st.write(f"**{row['Class']}**")

        st.progress(float(row["Confidence (%)"] / 100))

        st.write(f"{row['Confidence (%)']} %")

    st.markdown("---")

    # ==========================================
    # Charts
    # ==========================================

    st.subheader("📊 Prediction Analysis")

    chart1, chart2 = st.columns(2)

    with chart1:

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.bar(
            df["Class"],
            df["Confidence (%)"]
        )

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Confidence (%)")
        ax.set_title("Top 5 Prediction Confidence")

        plt.xticks(rotation=25)

        st.pyplot(fig)

    with chart2:

        fig2, ax2 = plt.subplots(figsize=(6, 6))

        ax2.pie(
            df["Confidence (%)"],
            labels=df["Class"],
            autopct="%1.1f%%",
            startangle=90
        )

        ax2.set_title("Prediction Distribution")

        st.pyplot(fig2)

    st.markdown("---")
        # ==========================================
    # Download Prediction Results
    # ==========================================

    st.subheader("📥 Download Prediction Results")

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇ Download CSV",
        data=csv,
        file_name="prediction_results.csv",
        mime="text/csv"
    )

    st.markdown("---")

    # ==========================================
    # Prediction History
    # ==========================================

    if "history" not in st.session_state:
        st.session_state.history = []

    st.session_state.history.append({
        "Prediction": best[1].replace("_", " ").title(),
        "Confidence (%)": round(best[2] * 100, 2),
        "Time": time.strftime("%H:%M:%S")
    })

    history = pd.DataFrame(st.session_state.history)

    st.subheader("🕒 Prediction History")

    st.dataframe(
        history,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # ==========================================
    # Statistics
    # ==========================================

    st.subheader("📈 Prediction Statistics")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Predictions Made",
        len(history)
    )

    c2.metric(
        "Highest Confidence",
        f"{history['Confidence (%)'].max():.2f}%"
    )

    c3.metric(
        "Average Confidence",
        f"{history['Confidence (%)'].mean():.2f}%"
    )

    st.markdown("---")

    # ==========================================
    # Model Information
    # ==========================================

    st.subheader("⚙ Model Information")

    info1, info2 = st.columns(2)

    with info1:

        st.info("""
### MobileNetV2

- Framework : TensorFlow / Keras
- Dataset : ImageNet
- Classes : 1000
- Input Size : 224 × 224
- Architecture : CNN
""")

    with info2:

        st.info(f"""
### Current Prediction

**Top Prediction**

{best[1].replace("_"," ").title()}

**Confidence**

{best[2]*100:.2f}%

**Prediction Time**

{elapsed:.3f} sec
""")

    st.markdown("---")
        # ==========================================
    # About Project
    # ==========================================

    st.subheader("ℹ️ About this Project")

    with st.expander("Click to View Project Details"):

        st.markdown("""
## 🤖 AI Image Recognition System

This project uses **MobileNetV2**, a pretrained Convolutional Neural Network (CNN)
trained on the **ImageNet** dataset containing over **1,000 object classes**.

### 🚀 Features

- 📤 Upload JPG, JPEG, PNG Images
- 🖼 Image Preview
- 🤖 AI Object Recognition
- 📊 Top-5 Predictions
- 📈 Confidence Progress Bars
- 📉 Bar Chart Visualization
- 🥧 Pie Chart Visualization
- 📥 Download Prediction Results (CSV)
- 🕒 Prediction History
- ⚡ Prediction Time
- 📈 Statistics Dashboard
- 📱 Responsive Streamlit Interface

### 🛠 Technologies Used

- Python
- Streamlit
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Pillow

### 📚 Deep Learning Model

- MobileNetV2
- Dataset: ImageNet
- Classes: 1000
- Input Size: 224 × 224

""")

    st.markdown("---")

    # ==========================================
    # Developer
    # ==========================================

    st.subheader("👨‍💻 Developer")

    st.success("""
**Suraj Kumar Singh**

B.Tech CSE Student

Data Analytics | Machine Learning | AI Enthusiast
""")

    st.markdown("---")

    # ==========================================
    # Footer
    # ==========================================

    st.markdown(
    """
    <div style='text-align:center;
                color:gray;
                padding:20px;'>

    <h3>🤖 AI Image Recognition System</h3>

    Built using ❤️ Streamlit & TensorFlow

    Developed by <b>Suraj Kumar Singh</b>

    © 2026 All Rights Reserved

    </div>
    """,
    unsafe_allow_html=True
    )

# ==========================================
# No Image Uploaded
# ==========================================

else:

    st.info("👆 Please upload a JPG, JPEG, or PNG image to begin prediction.")

    st.image(
        "https://images.unsplash.com/photo-1518770660439-4636190af475?w=900",
        caption="Upload an image to get started.",
        use_container_width=True
    )