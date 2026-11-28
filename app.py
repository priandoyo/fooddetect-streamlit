# ============================================================
# FoodDetect AI
# Food Image Classification using CLIP and YOLO26n-cls
# Streamlit Web Application
# ============================================================

import time
import streamlit as st
import torch

from PIL import Image
from transformers import pipeline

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

st.caption(
    "CLIP uses zero-shot classification, while YOLO "
    "uses pretrained image classification."
)

# ------------------------------------------------------------
# 2. Define food categories for CLIP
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
# 3. Hardware information
# ------------------------------------------------------------

hardware = "GPU" if torch.cuda.is_available() else "CPU"

# ------------------------------------------------------------
# 4. Load CLIP model (cached)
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
# 5. Load YOLO26n-cls model (cached)
# ------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_yolo_model():

    from ultralytics import YOLO

    start = time.perf_counter()

    model = YOLO("yolo26n-cls.pt")

    loading_time = time.perf_counter() - start

    return model, loading_time


# ------------------------------------------------------------
# 6. CLIP section
# ------------------------------------------------------------

st.header("1. OpenAI CLIP")

st.write(
    "CLIP compares the uploaded image against "
    "four food descriptions."
)

if st.button("Load CLIP Model"):

    try:

        with st.spinner("Loading OpenAI CLIP..."):

            clip_model, clip_loading_time = load_clip_model()

        st.session_state["clip_loaded"] = True

        st.success("CLIP model successfully loaded!")

        col1, col2, col3 = st.columns(3)

        col1.metric("AI Model", "CLIP ViT-B/32")
        col2.metric(
            "Model Loading",
            f"{clip_loading_time:.2f} sec"
        )
        col3.metric("Hardware", hardware)

    except Exception as e:

        st.error("Unable to load CLIP model.")
        st.exception(e)


if st.session_state.get("clip_loaded", False):

    st.success("CLIP is ready for image classification.")

# ------------------------------------------------------------
# 7. YOLO section
# ------------------------------------------------------------

st.divider()

st.header("2. YOLO26n-cls")

st.write(
    "YOLO uses its pretrained ImageNet classification "
    "categories to identify the uploaded food image."
)

if st.button("Load YOLO Model"):

    try:

        with st.spinner("Loading YOLO26n-cls..."):

            yolo_model, yolo_loading_time = load_yolo_model()

        st.session_state["yolo_loaded"] = True

        st.success("YOLO26n-cls model successfully loaded!")

        col1, col2, col3 = st.columns(3)

        col1.metric("AI Model", "YOLO26n-cls")
        col2.metric(
            "Model Loading",
            f"{yolo_loading_time:.2f} sec"
        )
        col3.metric("Hardware", hardware)

    except Exception as e:

        st.error("Unable to load YOLO model.")
        st.exception(e)


if st.session_state.get("yolo_loaded", False):

    st.success("YOLO26n-cls is ready for image classification.")

# ------------------------------------------------------------
# 8. Shared image upload
# ------------------------------------------------------------

st.divider()

st.header("3. Upload Food Image")

uploaded_file = st.file_uploader(
    "Upload your food image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")

    st.image(
        image,
        use_container_width=True
    )

    st.divider()

    # --------------------------------------------------------
    # 9. CLIP prediction
    # --------------------------------------------------------

    st.header("4. CLIP Prediction")

    st.caption(
        "Zero-shot image classification using text descriptions."
    )

    if st.button("🔍 Analyze with CLIP", type="primary"):

        try:

            with st.spinner("CLIP is analyzing your image..."):

                clip_model, clip_loading_time = load_clip_model()

                start = time.perf_counter()

                clip_results = clip_model(
                    image,
                    candidate_labels=FOOD_LABELS
                )

                clip_inference_time = time.perf_counter() - start

            best = clip_results[0]

            predicted_food = FOOD_NAMES[best["label"]]
            confidence = best["score"] * 100

            st.success(
                f"CLIP Prediction: {predicted_food}"
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Confidence Score",
                f"{confidence:.2f}%"
            )

            col2.metric(
                "Inference Time",
                f"{clip_inference_time:.3f} sec"
            )

            st.subheader("CLIP Predictions")

            for result in clip_results:

                food = FOOD_NAMES[result["label"]]
                score = float(result["score"])

                st.write(f"**{food}** — {score:.2%}")

                st.progress(score)

            st.subheader("CLIP Performance Report")

            st.write("**AI Model:** OpenAI CLIP ViT-B/32")
            st.write("**Classification:** Zero-Shot Learning")
            st.write("**Hardware:**", hardware)
            st.write("**Categories:** 4")
            st.write(
                "**Model Loading Time:**",
                f"{clip_loading_time:.2f} seconds"
            )

        except Exception as e:

            st.error("CLIP classification failed.")
            st.exception(e)

    # --------------------------------------------------------
    # 10. YOLO26n-cls prediction
    # --------------------------------------------------------

    st.divider()

    st.header("5. YOLO26n-cls Prediction")

    st.caption(
        "Classification using YOLO's pretrained ImageNet classes. "
        "These are not restricted to the four CLIP categories."
    )

    if st.button("🔍 Analyze with YOLO26n-cls"):

        try:

            with st.spinner("YOLO is analyzing your image..."):

                # Load YOLO only when requested
                yolo_model, yolo_loading_time = load_yolo_model()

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

                best_confidence = (
                    float(top5_scores[0]) * 100
                )

                st.success(
                    f"YOLO Prediction: {best_label}"
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Confidence Score",
                    f"{best_confidence:.2f}%"
                )

                col2.metric(
                    "Inference Time",
                    f"{yolo_inference_time:.3f} sec"
                )

                col3.metric(
                    "Model Loading",
                    f"{yolo_loading_time:.2f} sec"
                )

                st.subheader("YOLO Top 5 Predictions")

                for class_id, confidence in zip(
                    top5_ids,
                    top5_scores
                ):

                    label = yolo_result.names[int(class_id)]
                    score = float(confidence)

                    st.write(
                        f"**{label}** — {score:.2%}"
                    )

                    st.progress(score)

                st.subheader("YOLO Performance Report")

                st.write("**AI Model:** YOLO26n-cls")
                st.write(
                    "**Classification:** "
                    "Supervised Image Classification"
                )

                st.write("**Hardware:**", hardware)

                st.write("**Output:** Top 5 pretrained classes")

                st.write(
                    "**Model Loading Time:**",
                    f"{yolo_loading_time:.2f} seconds"
                )

            else:

                st.error(
                    "YOLO did not return classification probabilities."
                )

        except Exception as e:

            st.error(
                "YOLO model could not be loaded or executed."
            )

            st.exception(e)

# ------------------------------------------------------------
# 11. Footer
# ------------------------------------------------------------

st.divider()

st.caption(
    "FoodDetect AI | Python | PyTorch | Hugging Face | "
    "Ultralytics YOLO | Streamlit"
)
