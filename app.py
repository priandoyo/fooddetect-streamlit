
# ============================================================
# FoodDetect AI
# Food Image Classification using OpenAI CLIP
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
    "Upload a food image and let OpenAI CLIP "
    "identify what is on your plate."
)

st.caption(
    "Supported categories: Soup | Spaghetti | Burger | Fried Chicken"
)

# ------------------------------------------------------------
# 2. Define food categories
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
# 3. Load CLIP model (cached)
# ------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_model():

    start = time.perf_counter()

    device = 0 if torch.cuda.is_available() else -1

    model = pipeline(
        "zero-shot-image-classification",
        model="openai/clip-vit-base-patch32",
        device=device
    )

    loading_time = time.perf_counter() - start

    hardware = "GPU" if torch.cuda.is_available() else "CPU"

    return model, loading_time, hardware


# ------------------------------------------------------------
# 4. Load model
# ------------------------------------------------------------

with st.spinner("Loading OpenAI CLIP model..."):

    model, loading_time, hardware = load_model()

st.success("CLIP model successfully loaded!")

# ------------------------------------------------------------
# 5. Display model information
# ------------------------------------------------------------

col1, col2, col3 = st.columns(3)

col1.metric("AI Model", "CLIP ViT-B/32")
col2.metric("Model Loading", f"{loading_time:.2f} sec")
col3.metric("Hardware", hardware)

st.divider()

# ------------------------------------------------------------
# 6. Image upload
# ------------------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload your food image",
    type=["jpg", "jpeg", "png"]
)

# ------------------------------------------------------------
# 7. Image classification
# ------------------------------------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    left, right = st.columns(2)

    with left:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

    with right:

        st.subheader("AI Food Prediction")

        if st.button("🔍 Detect Food", type="primary"):

            with st.spinner("AI is analyzing your image..."):

                start = time.perf_counter()

                results = model(
                    image,
                    candidate_labels=FOOD_LABELS
                )

                inference_time = time.perf_counter() - start

            # Highest prediction
            best = results[0]

            predicted_food = FOOD_NAMES[best["label"]]
            confidence = best["score"] * 100

            st.success(f"Prediction: {predicted_food}")

            st.metric(
                "Confidence Score",
                f"{confidence:.2f}%"
            )

            st.metric(
                "Inference Time",
                f"{inference_time:.3f} seconds"
            )

            st.divider()

            st.subheader("All Predictions")

            for result in results:

                food = FOOD_NAMES[result["label"]]
                score = result["score"]

                st.write(
                    f"**{food}** — {score:.2%}"
                )

                st.progress(float(score))

            st.divider()

            st.subheader("Performance Report")

            st.write("**AI Model:** OpenAI CLIP ViT-B/32")
            st.write("**Classification:** Zero-Shot Learning")
            st.write("**Hardware:**", hardware)
            st.write("**Number of Categories:** 4")

# ------------------------------------------------------------
# 8. Footer
# ------------------------------------------------------------

st.divider()

st.caption(
    "FoodDetect AI | Python | PyTorch | Hugging Face | Streamlit"
)
