import time
import streamlit as st
import torch

from PIL import Image
from transformers import pipeline
from ultralytics import YOLO

# ------------------------------------------------------------
# 1. Application configuration
# ------------------------------------------------------------

st.set_page_config(
    page_title="FoodDetect AI",
    page_icon="🍽️",
    layout="wide"
)

st.title("🍽️ FoodDetect AI by Anjar Priandoyo")
st.subheader("AI-Powered Food Image Classification")

st.write(
    "Upload a food image and compare predictions from "
    "OpenAI CLIP and YOLO26n-cls."
)

# ------------------------------------------------------------
# 2. CLIP food categories
# ------------------------------------------------------------

FOOD_LABELS = [
    "a bowl of soup",
    "a plate of spaghetti",
    "a hamburger or cheeseburger",
    "crispy fried chicken"
]

FOOD_NAMES = {
    "a bowl of soup": "🍲 Soup",
    "a plate of spaghetti": "🍝 Spaghetti",
    "a hamburger or cheeseburger": "🍔 Burger",
    "crispy fried chicken": "🍗 Fried Chicken"
}

# ------------------------------------------------------------
# 3. Load CLIP model
# ------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_clip_model():

    start = time.perf_counter()

    device = 0 if torch.cuda.is_available() else -1

    model = pipeline(
        "zero-shot-image-classification",
        model="openai/clip-vit-base-patch32",
        device=device
    )

    loading_time = time.perf_counter() - start

    return model, loading_time


# ------------------------------------------------------------
# 4. Load YOLO26n-cls model
# ------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_yolo_model():

    start = time.perf_counter()

    model = YOLO("yolo26n-cls.pt")

    loading_time = time.perf_counter() - start

    return model, loading_time


hardware = "GPU" if torch.cuda.is_available() else "CPU"

# ------------------------------------------------------------
# 5. CLIP section
# ------------------------------------------------------------

st.header("1. OpenAI CLIP")

with st.spinner("Loading CLIP model..."):
    clip_model, clip_loading_time = load_clip_model()

st.success("CLIP model successfully loaded!")

col1, col2, col3 = st.columns(3)

col1.metric("AI Model", "CLIP ViT-B/32")
col2.metric("Model Loading", f"{clip_loading_time:.2f} sec")
col3.metric("Hardware", hardware)

st.divider()

# ------------------------------------------------------------
# 6. YOLO section
# ------------------------------------------------------------

st.header("2. YOLO26n-cls")

with st.spinner("Loading YOLO classification model..."):
    yolo_model, yolo_loading_time = load_yolo_model()

st.success("YOLO26n-cls model successfully loaded!")

col1, col2, col3 = st.columns(3)

col1.metric("AI Model", "YOLO26n-cls")
col2.metric("Model Loading", f"{yolo_loading_time:.2f} sec")
col3.metric("Hardware", hardware)

st.divider()

# ------------------------------------------------------------
# 7. Shared image upload
# ------------------------------------------------------------

st.header("3. Upload Food Image")

uploaded_file = st.file_uploader(
    "Upload your food image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")
    st.image(image, use_container_width=True)

    st.divider()

    # --------------------------------------------------------
    # 8. CLIP prediction
    # --------------------------------------------------------

    st.header("4. CLIP Prediction")

    st.caption("Zero-shot image classification using text descriptions.")

    if st.button("🔍 Analyze with CLIP", type="primary"):

        with st.spinner("CLIP is analyzing your image..."):

            start = time.perf_counter()

            clip_results = clip_model(
                image,
                candidate_labels=FOOD_LABELS
            )

            clip_inference_time = time.perf_counter() - start

        best = clip_results[0]

        predicted_food = FOOD_NAMES[best["label"]]
        confidence = best["score"] * 100

        st.success(f"CLIP Prediction: {predicted_food}")

        col1, col2 = st.columns(2)

        col1.metric("Confidence", f"{confidence:.2f}%")
        col2.metric("Inference Time", f"{clip_inference_time:.3f} sec")

        st.subheader("CLIP Predictions")

        for result in clip_results:

            food = FOOD_NAMES[result["label"]]
            score = float(result["score"])

            st.write(f"**{food}** — {score:.2%}")
            st.progress(score)

        st.subheader("CLIP Performance Report")

        st.write("**AI Model:** CLIP ViT-B/32")
        st.write("**Classification:** Zero-Shot Learning")
        st.write("**Hardware:**", hardware)
        st.write("**Categories:** 4")

    st.divider()

    # --------------------------------------------------------
    # 9. YOLO26n-cls prediction
    # --------------------------------------------------------

    st.header("5. YOLO26n-cls Prediction")

    st.caption(
        "Classification using YOLO's pretrained ImageNet classes. "
        "Unlike CLIP, it does not use the four custom food labels."
    )

    if st.button("🔍 Analyze with YOLO26n-cls"):

        with st.spinner("YOLO is analyzing your image..."):

            start = time.perf_counter()

            yolo_result = yolo_model.predict(
                image,
                imgsz=224,
                verbose=False
            )[0]

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            yolo_inference_time = time.perf_counter() - start

        if yolo_result.probs is not None:

            top5_ids = yolo_result.probs.top5
            top5_scores = yolo_result.probs.top5conf

            best_id = int(top5_ids[0])
            best_label = yolo_result.names[best_id]
            best_confidence = float(top5_scores[0]) * 100

            st.success(f"YOLO Prediction: {best_label}")

            col1, col2 = st.columns(2)

            col1.metric("Confidence", f"{best_confidence:.2f}%")
            col2.metric("Inference Time", f"{yolo_inference_time:.3f} sec")

            st.subheader("YOLO Top 5 Predictions")

            for class_id, confidence in zip(top5_ids, top5_scores):

                label = yolo_result.names[int(class_id)]
                score = float(confidence)

                st.write(f"**{label}** — {score:.2%}")
                st.progress(score)

            st.subheader("YOLO Performance Report")

            st.write("**AI Model:** YOLO26n-cls")
            st.write("**Classification:** Supervised Image Classification")
            st.write("**Hardware:**", hardware)
            st.write("**Output:** Top 5 pretrained classes")

        else:
            st.error("YOLO did not return classification probabilities.")

# ------------------------------------------------------------
# 10. Footer
# ------------------------------------------------------------

st.divider()

st.caption(
    "FoodDetect AI | Python | PyTorch | Hugging Face | "
    "Ultralytics YOLO | Streamlit"
)
