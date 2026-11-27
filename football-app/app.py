import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Football Player Detection", page_icon="⚽", layout="wide")

st.title("⚽ Football Player Detection")
st.caption("YOLO11 model trained on the Roboflow Football Players Detection dataset")


@st.cache_resource
def load_model():
    return YOLO("best.pt")


model = load_model()

conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
st.sidebar.write("Classes:", ", ".join(model.names.values()))

file = st.file_uploader("Upload a football match image", type=["jpg", "jpeg", "png"])

if file is None:
    st.info("Upload an image to start.")
else:
    image = Image.open(file).convert("RGB")
    with st.spinner("Detecting..."):
        result = model.predict(np.array(image), conf=conf, imgsz=960)[0]
    annotated = result.plot()[:, :, ::-1]  # BGR -> RGB

    col1, col2 = st.columns(2)
    col1.subheader("Original")
    col1.image(image, use_container_width=True)
    col2.subheader("Detections")
    col2.image(annotated, use_container_width=True)

    st.subheader("Count per class")
    classes = result.boxes.cls.cpu().numpy().astype(int).tolist()
    counts = {name: classes.count(i) for i, name in model.names.items()}
    cols = st.columns(len(counts))
    for c, (name, n) in zip(cols, counts.items()):
        c.metric(name, n)
