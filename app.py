import io
import time
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# 1. Page Configuration
st.set_page_config(
    page_title="Football Vision AI | Player & Ball Detection",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Modern Custom Styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .hero-box {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, rgba(59, 130, 246, 0.10) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.5rem;
    }
    
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #10B981 0%, #38BDF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.4rem;
    }
    
    .hero-desc {
        color: #94A3B8;
        font-size: 0.95rem;
        margin-bottom: 0;
    }
    
    .metric-badge {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1rem 0.5rem;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    }
    .metric-num {
        font-size: 1.7rem;
        font-weight: 700;
        color: #10B981;
    }
    .metric-title {
        font-size: 0.8rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# 3. Model Loading with Cache
@st.cache_resource(show_spinner=False)
def load_yolo_model():
    return YOLO("best.pt")

model = load_yolo_model()
class_names = model.names

# 4. Sidebar Controls
with st.sidebar:
    st.markdown("### ⚙️ Detection Settings")
    conf = st.slider("🎯 Confidence Threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05)
    iou = st.slider("겹 IOU / NMS Threshold", min_value=0.1, max_value=0.9, value=0.45, step=0.05)
    
    st.markdown("---")
    st.markdown("### 🏷️ Filter Classes")
    selected_classes = st.multiselect(
        "Choose classes to detect:",
        options=list(class_names.values()),
        default=list(class_names.values()),
    )
    
    st.markdown("---")
    st.markdown("### ℹ️ Model Details")
    st.caption(f"**Architecture:** YOLO11 Custom Trained")
    st.caption(f"**Classes ({len(class_names)}):** {', '.join(class_names.values())}")
    st.caption("**Hardware:** CPU (Streamlit Cloud)")

# 5. Hero Banner
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">⚽ Football Match Vision AI</div>
        <div class="hero-desc">Real-time object detection for football match footage: players, referees, goalkeepers & the ball.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 6. File Uploader
uploaded_file = st.file_uploader("📤 Drag & Drop or Upload a Match Image (JPG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is None:
    st.info("👆 Upload an image of a football pitch or match above to see the AI in action.")
else:
    image = Image.open(uploaded_file).convert("RGB")
    
    # Class IDs filter
    name_to_id = {name: i for i, name in class_names.items()}
    filter_ids = [name_to_id[name] for name in selected_classes] if selected_classes else None
    
    with st.spinner("⚡ Running YOLO detection..."):
        t0 = time.perf_counter()
        results = model.predict(
            np.array(image),
            conf=conf,
            iou=iou,
            classes=filter_ids,
            imgsz=960,
        )[0]
        inference_time = (time.perf_counter() - t0) * 1000  # in ms
    
    # Process detections
    annotated = results.plot()[:, :, ::-1]  # BGR to RGB
    annotated_pil = Image.fromarray(annotated)
    
    boxes = results.boxes
    detected_classes = boxes.cls.cpu().numpy().astype(int).tolist() if len(boxes) > 0 else []
    total_detected = len(detected_classes)
    
    # Count per class
    counts = {name: detected_classes.count(name_to_id[name]) for name in selected_classes}
    
    st.markdown("### 📊 Summary Metrics")
    metric_cols = st.columns(len(counts) + 2)
    
    with metric_cols[0]:
        st.markdown(
            f"""
            <div class="metric-badge">
                <div class="metric-num">{total_detected}</div>
                <div class="metric-title">Total Objects</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        
    with metric_cols[1]:
        st.markdown(
            f"""
            <div class="metric-badge">
                <div class="metric-num" style="color: #38BDF8;">{inference_time:.0f}<span style="font-size: 1rem;">ms</span></div>
                <div class="metric-title">Inference Time</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        
    for idx, (c_name, count) in enumerate(counts.items()):
        with metric_cols[idx + 2]:
            st.markdown(
                f"""
                <div class="metric-badge">
                    <div class="metric-num" style="color: #F59E0B;">{count}</div>
                    <div class="metric-title">{c_name}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Tabs for Visuals and Data
    tab_view, tab_data = st.tabs(["🖼️ Visual Detections", "📋 Detection Data"])
    
    with tab_view:
        col_orig, col_annot = st.columns(2)
        with col_orig:
            st.subheader("Original Image")
            st.image(image, use_container_width=True)
        with col_annot:
            st.subheader("AI Detections")
            st.image(annotated, use_container_width=True)
            
        # Download Button
        buf = io.BytesIO()
        annotated_pil.save(buf, format="JPEG", quality=95)
        byte_im = buf.getvalue()
        
        st.download_button(
            label="📥 Download Annotated Image",
            data=byte_im,
            file_name="football_detected.jpg",
            mime="image/jpeg",
        )
        
    with tab_data:
        if total_detected > 0:
            confidences = boxes.conf.cpu().numpy().tolist()
            xyxy = boxes.xyxy.cpu().numpy().tolist()
            
            data_rows = []
            for i in range(total_detected):
                cls_id = detected_classes[i]
                data_rows.append({
                    "ID": i + 1,
                    "Class": class_names.get(cls_id, str(cls_id)),
                    "Confidence": f"{confidences[i] * 100:.1f}%",
                    "Bounding Box (x1, y1, x2, y2)": [round(coord, 1) for coord in xyxy[i]],
                })
            st.dataframe(data_rows, use_container_width=True)
        else:
            st.info("No objects detected with the current confidence threshold.")
