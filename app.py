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
    decode_predictions,
)

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="AI Image Recognition System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------
# Custom CSS
# ----------------------------
st.markdown("""
<style>

.main{
    background:#f7f9fc;
}

h1,h2,h3{
    color:#0E1117;
}

.stButton>button{
    background:#0072ff;
    color:white;
    border-radius:8px;
    height:45px;
    width:100%;
    font-size:18px;
}

.stProgress > div > div > div > div{
    background:#0072ff;
}

.metric-card{
padding:15px;
border-radius:10px;
background:white;
box-shadow:0px 3px 10px rgba(0,0,0,.15);
text-align:center;
}

.footer{
text-align:center;
font-size:14px;
color:gray;
padding:20px;
}

</style>
""",unsafe_allow_html=True)

# ----------------------------
# Sidebar
# ----------------------------

st.sidebar.title("🤖 AI Image Recognition")

st.sidebar.markdown("---")

st.sidebar.info("""
This application uses **MobileNetV2**
trained on **ImageNet (1000 Classes)**.

Upload an image to identify
objects using Deep Learning.
""")

st.sidebar.markdown("---")

st.sidebar.subheader("Model Information")

st.sidebar.write("Model : MobileNetV2")

st.sidebar.write("Framework : TensorFlow")

st.sidebar.write("Input Size : 224 x 224")

st.sidebar.write("Dataset : ImageNet")

st.sidebar.markdown("---")

st.sidebar.success("Developed using Streamlit")

# ----------------------------
# Load Model
# ----------------------------

@st.cache_resource
def load_model():

    return MobileNetV2(weights="imagenet")

model = load_model()

# ----------------------------
# Header
# ----------------------------

st.title("🤖 AI Image Recognition System")

st.write(
"""
Upload an image and let the AI predict what it sees.

The application returns the **Top-5 predictions**
along with confidence scores.
"""
)

st.markdown("---")

# ----------------------------
# Upload
# ----------------------------

uploaded_file = st.file_uploader(
"📁 Upload Image",
type=["jpg","jpeg","png"]
)

# ----------------------------
# Prediction
# ----------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1,col2 = st.columns([1,1])

    with col1:

        st.subheader("Uploaded Image")

        st.image(image,use_container_width=True)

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

        st.subheader("Prediction")

        st.success(
            f"✅ {best[1].replace('_',' ').title()}"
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

    st.subheader("Top 5 Predictions")

    data=[]

    for _,label,prob in decoded:

        data.append({

            "Class":label.replace("_"," ").title(),

            "Confidence (%)":round(prob*100,2)

        })

    df=pd.DataFrame(data)

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.subheader("Confidence Levels")

    for _,row in df.iterrows():

        st.write(f"**{row['Class']}**")

        st.progress(float(row["Confidence (%)"]/100))

        st.write(f"{row['Confidence (%)']} %")

# ============================================================
# Charts
# ============================================================

st.markdown("---")
st.subheader("📊 Prediction Analysis")

chart1, chart2 = st.columns(2)

with chart1:

    fig, ax = plt.subplots(figsize=(8,5))

    ax.bar(
        df["Class"],
        df["Confidence (%)"]
    )

    ax.set_xlabel("Predicted Classes")
    ax.set_ylabel("Confidence (%)")
    ax.set_title("Top-5 Prediction Confidence")
    plt.xticks(rotation=25)

    st.pyplot(fig)

with chart2:

    fig2, ax2 = plt.subplots(figsize=(7,7))

    ax2.pie(
        df["Confidence (%)"],
        labels=df["Class"],
        autopct="%1.1f%%",
        startangle=90
    )

    ax2.set_title("Prediction Distribution")

    st.pyplot(fig2)

# ============================================================
# Download Results
# ============================================================

st.markdown("---")

st.subheader("📥 Download Prediction Results")

csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    "⬇ Download CSV",
    csv,
    "prediction_results.csv",
    "text/csv"
)

# ============================================================
# Prediction History
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

st.session_state.history.append({
    "Prediction":best[1].replace("_"," ").title(),
    "Confidence":round(best[2]*100,2)
})

history = pd.DataFrame(st.session_state.history)

st.markdown("---")

st.subheader("🕒 Prediction History")

st.dataframe(
    history,
    use_container_width=True,
    hide_index=True
)

# ============================================================
# Statistics
# ============================================================

st.markdown("---")

st.subheader("📈 Prediction Statistics")

m1,m2,m3 = st.columns(3)

m1.metric(
    "Predictions Made",
    len(history)
)

m2.metric(
    "Highest Confidence",
    f"{history['Confidence'].max():.2f}%"
)

m3.metric(
    "Average Confidence",
    f"{history['Confidence'].mean():.2f}%"
)

# ============================================================
# Model Performance
# ============================================================

st.markdown("---")

st.subheader("⚙ Model Information")

col1,col2 = st.columns(2)

with col1:

    st.info("""
**Model Name**

• MobileNetV2

**Framework**

• TensorFlow / Keras

**Dataset**

• ImageNet

**Classes**

• 1000
""")

with col2:

    st.info(f"""
**Image Size**

224 × 224

**Prediction Time**

{elapsed:.3f} seconds

**Top Prediction**

{best[1].replace("_"," ").title()}

**Confidence**

{best[2]*100:.2f}%
""")

# ============================================================
# About Project
# ============================================================

st.markdown("---")

with st.expander("ℹ About this Project"):

    st.write("""
This project demonstrates Image Classification using the
MobileNetV2 Deep Learning model trained on ImageNet.

### Features

✅ Upload Images

✅ Image Preview

✅ AI Prediction

✅ Top-5 Predictions

✅ Confidence Bars

✅ Bar Chart

✅ Pie Chart

✅ Prediction History

✅ CSV Export

✅ Responsive Dashboard

Built using

• Streamlit

• TensorFlow

• Keras

• NumPy

• Pandas

• Matplotlib
""")

# ============================================================
# Footer
# ============================================================

st.markdown("---")

st.markdown(
"""
<div class="footer">

<h3>🤖 AI Image Recognition System</h3>

Built using Streamlit & TensorFlow

Developed by <b>Suraj Kumar Singh</b>

© 2026 All Rights Reserved

</div>
""",
unsafe_allow_html=True
)