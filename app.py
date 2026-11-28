# ============================================================
# FoodDetect AI
# Food Image Classification using 3 AI Models
#
# 1. OpenAI CLIP ViT-B/32
# 2. YOLO26n-cls
# 3. ViT-Base Food-101
#
# Framework: Streamlit
# ============================================================


# ------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ------------------------------------------------------------

import time

import streamlit as st
import torch

from PIL import Image

from transformers import (
    pipeline,
    AutoImageProcessor,
    AutoModelForImageClassification
)


# ------------------------------------------------------------
# 2. APPLICATION CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="FoodDetect AI",
    page_icon="🍽️",
    layout="wide"
)

st.title("🍽️ FoodDetect AI")

st.subheader(
    "AI-Powered Food Image Classification"
)

st.write(
    "Compare three AI models for food image classification: "
    "OpenAI CLIP, YOLO26n-cls and ViT-Base Food-101."
)

st.caption(
    "Compare model architecture, parameter count, weight size, "
    "loading time and inference performance."
)


# ------------------------------------------------------------
# 3. HARDWARE INFORMATION
# ------------------------------------------------------------

hardware = (
    "GPU" if torch.cuda.is_available()
    else "CPU"
)

device = (
    0 if torch.cuda.is_available()
    else -1
)

torch_device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ------------------------------------------------------------
# 4. FOOD CATEGORIES FOR CLIP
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
# 5. MODEL STATISTICS
# ------------------------------------------------------------

def get_model_stats(model):

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    total_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )

    model_size_mb = (
        total_bytes / (1024 * 1024)
    )

    return {
        "parameters": total_parameters,
        "size_mb": model_size_mb
    }


# ------------------------------------------------------------
# 6. DISPLAY MODEL PERFORMANCE
# ------------------------------------------------------------

def show_model_metrics(
    model,
    loading_time,
    inference_time=None
):

    stats = get_model_stats(model)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Parameters",
        f"{stats['parameters'] / 1_000_000:.2f}M"
    )

    col2.metric(
        "Weight Size",
        f"{stats['size_mb']:.2f} MB"
    )

    col3.metric(
        "Model Loading",
        f"{loading_time:.2f} sec"
    )

    if inference_time is not None:

        col4.metric(
            "Inference Time",
            f"{inference_time:.3f} sec"
        )

    else:

        col4.metric(
            "Hardware",
            hardware
        )

    st.caption(
        "Weight size is calculated from model parameter tensors. "
        "It excludes runtime memory, activations and other "
        "application dependencies."
    )


# ------------------------------------------------------------
# 7. GPU SYNCHRONIZATION
# ------------------------------------------------------------

def synchronize_gpu():

    if torch.cuda.is_available():

        torch.cuda.synchronize()


# ------------------------------------------------------------
# 8. LOAD CLIP MODEL
# ------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_clip_model():

    start = time.perf_counter()

    model = pipeline(
        "zero-shot-image-classification",
        model="openai/clip-vit-base-patch32",
        device=device
    )

    loading_time = (
        time.perf_counter() - start
    )

    return model, loading_time


# ------------------------------------------------------------
# 9. LOAD YOLO MODEL
# ------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_yolo_model():

    from ultralytics import YOLO

    start = time.perf_counter()

    model = YOLO(
        "yolo26n-cls.pt"
    )

    loading_time = (
        time.perf_counter() - start
    )

    return model, loading_time


# ------------------------------------------------------------
# 10. LOAD VIT FOOD-101 MODEL
# ------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_food101_model():

    start = time.perf_counter()

    model_id = (
        "ericmconnelly/finetuned-food101"
    )

    processor = AutoImageProcessor.from_pretrained(
        model_id
    )

    model = AutoModelForImageClassification.from_pretrained(
        model_id
    )

    model.eval()

    model.to(torch_device)

    loading_time = (
        time.perf_counter() - start
    )

    return model, processor, loading_time


# ------------------------------------------------------------
# 11. LOAD AI MODELS
# ------------------------------------------------------------

st.divider()

st.header("1. AI Model Selection")

st.write(
    "Load the models you want to compare. "
    "Models are cached after their first successful load."
)

col1, col2, col3 = st.columns(3)


# CLIP

with col1:

    st.subheader("1. CLIP")

    st.caption(
        "Zero-Shot Classification"
    )

    if st.button("Load CLIP Model"):

        try:

            with st.spinner("Loading CLIP..."):

                model, loading_time = (
                    load_clip_model()
                )

            st.session_state["clip_loaded"] = True

            st.success(
                f"CLIP loaded in {loading_time:.2f} seconds"
            )

        except Exception as e:

            st.error("Unable to load CLIP.")

            st.exception(e)


# YOLO

with col2:

    st.subheader("2. YOLO26n-cls")

    st.caption(
        "ImageNet Classification"
    )

    if st.button("Load YOLO Model"):

        try:

            with st.spinner("Loading YOLO..."):

                model, loading_time = (
                    load_yolo_model()
                )

            st.session_state["yolo_loaded"] = True

            st.success(
                f"YOLO loaded in {loading_time:.2f} seconds"
            )

        except Exception as e:

            st.error("Unable to load YOLO.")

            st.exception(e)


# ViT-Base

with col3:

    st.subheader("3. ViT-Base Food-101")

    st.caption(
        "Food-101 Classification"
    )

    if st.button("Load ViT-Base Model"):

        try:

            with st.spinner("Loading ViT-Base..."):

                model, processor, loading_time = (
                    load_food101_model()
                )

            st.session_state["food101_loaded"] = True

            st.success(
                f"ViT-Base loaded in {loading_time:.2f} seconds"
            )

        except Exception as e:

            st.error("Unable to load ViT-Base.")

            st.exception(e)


# ------------------------------------------------------------
# 12. UPLOAD FOOD IMAGE
# ------------------------------------------------------------

st.divider()

st.header("2. Upload Food Image")

uploaded_file = st.file_uploader(
    "Upload your food image",
    type=[
        "jpg",
        "jpeg",
        "png"
    ]
)


if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.subheader("Uploaded Image")

    st.image(
        image,
        use_container_width=True
    )

    st.divider()

    st.header("3. AI Classification Results")


    # ========================================================
    # OPTION 1: OPENAI CLIP
    # ========================================================

    st.subheader(
        "Option 1 — OpenAI CLIP ViT-B/32"
    )

    st.write(
        "Zero-shot image classification using four custom "
        "food descriptions."
    )

    if st.button("Analyze with CLIP"):

        try:

            with st.spinner(
                "CLIP is analyzing the image..."
            ):

                clip_model, loading_time = (
                    load_clip_model()
                )

                synchronize_gpu()

                start = time.perf_counter()

                results = clip_model(
                    image,
                    candidate_labels=FOOD_LABELS
                )

                synchronize_gpu()

                inference_time = (
                    time.perf_counter() - start
                )

            best = results[0]

            predicted_food = FOOD_NAMES[
                best["label"]
            ]

            st.success(
                f"CLIP Prediction: {predicted_food}"
            )

            show_model_metrics(
                clip_model.model,
                loading_time,
                inference_time
            )

            st.write(
                "**CLIP Predictions**"
            )

            for result in results:

                food = FOOD_NAMES[
                    result["label"]
                ]

                score = float(
                    result["score"]
                )

                st.write(
                    f"**{food}** — {score:.2%}"
                )

                st.progress(score)

            st.caption(
                "Model: OpenAI CLIP ViT-B/32 | "
                "Learning: Zero-Shot | "
                "Categories: 4 | "
                f"Hardware: {hardware}"
            )

        except Exception as e:

            st.error(
                "CLIP classification failed."
            )

            st.exception(e)


    # ========================================================
    # OPTION 2: YOLO26n-cls
    # ========================================================

    st.divider()

    st.subheader(
        "Option 2 — YOLO26n-cls"
    )

    st.write(
        "General-purpose image classification using "
        "pretrained ImageNet categories."
    )

    if st.button("Analyze with YOLO"):

        try:

            with st.spinner(
                "YOLO is analyzing the image..."
            ):

                yolo_model, loading_time = (
                    load_yolo_model()
                )

                synchronize_gpu()

                start = time.perf_counter()

                result = yolo_model.predict(
                    image,
                    imgsz=224,
                    verbose=False
                )[0]

                synchronize_gpu()

                inference_time = (
                    time.perf_counter() - start
                )

            if result.probs is not None:

                top5_ids = result.probs.top5

                top5_scores = (
                    result.probs.top5conf
                )

                best_id = int(
                    top5_ids[0]
                )

                best_label = result.names[
                    best_id
                ]

                st.success(
                    f"YOLO Prediction: {best_label}"
                )

                show_model_metrics(
                    yolo_model.model,
                    loading_time,
                    inference_time
                )

                st.write(
                    "**YOLO Top 5 Predictions**"
                )

                for class_id, confidence in zip(
                    top5_ids,
                    top5_scores
                ):

                    label = result.names[
                        int(class_id)
                    ]

                    score = float(
                        confidence
                    )

                    st.write(
                        f"**{label}** — {score:.2%}"
                    )

                    st.progress(score)

                st.caption(
                    "Model: YOLO26n-cls | "
                    "Learning: Supervised Classification | "
                    "Categories: ImageNet | "
                    f"Hardware: {hardware}"
                )

            else:

                st.error(
                    "YOLO did not return classification probabilities."
                )

        except Exception as e:

            st.error(
                "YOLO classification failed."
            )

            st.exception(e)


    # ========================================================
    # OPTION 3: VIT-BASE FOOD-101
    # ========================================================

    st.divider()

    st.subheader(
        "Option 3 — ViT-Base Food-101"
    )

    st.write(
        "Food-specialised image classification using "
        "a Vision Transformer fine-tuned on Food-101."
    )

    if st.button(
        "Analyze with ViT-Base Food-101",
        type="primary"
    ):

        try:

            with st.spinner(
                "ViT-Base is analyzing the image..."
            ):

                # Load model and processor

                model, processor, loading_time = (
                    load_food101_model()
                )

                # Prepare image

                inputs = processor(
                    images=image,
                    return_tensors="pt"
                )

                inputs = {
                    key: value.to(torch_device)
                    for key, value in inputs.items()
                }

                # Run inference

                synchronize_gpu()

                start = time.perf_counter()

                with torch.inference_mode():

                    outputs = model(
                        **inputs
                    )

                    probabilities = torch.softmax(
                        outputs.logits,
                        dim=-1
                    )

                synchronize_gpu()

                inference_time = (
                    time.perf_counter() - start
                )

            # Get model labels

            id2label = model.config.id2label

            def get_food_label(index):

                return id2label.get(
                    str(index),
                    id2label.get(
                        index,
                        str(index)
                    )
                )

            # Get top 5 predictions

            scores, indices = torch.topk(
                probabilities[0],
                k=min(
                    5,
                    probabilities.shape[1]
                )
            )

            best_index = int(
                indices[0].item()
            )

            best_label = get_food_label(
                best_index
            )

            best_confidence = float(
                scores[0].item()
            )

            # Display prediction

            st.success(
                f"ViT-Base Prediction: {best_label}"
            )

            # Display model metrics

            show_model_metrics(
                model,
                loading_time,
                inference_time
            )

            # Display top 5 predictions

            st.write(
                "**Food-101 Top 5 Predictions**"
            )

            for index, score in zip(
                indices,
                scores
            ):

                class_index = int(
                    index.item()
                )

                label = get_food_label(
                    class_index
                )

                confidence = float(
                    score.item()
                )

                st.write(
                    f"**{label}** — {confidence:.2%}"
                )

                st.progress(confidence)

            st.caption(
                "Model: ViT-Base Patch16 | "
                "Dataset: Food-101 | "
                f"Categories: {model.config.num_labels} | "
                f"Hardware: {hardware}"
            )

            st.info(
                "This model is fine-tuned for Food-101 "
                "classification. Its performance on Indonesian "
                "dishes and images outside the Food-101 categories "
                "has not been established."
            )

        except Exception as e:

            st.error(
                "ViT-Base classification failed."
            )

            st.exception(e)


# ------------------------------------------------------------
# 13. FOOTER
# ------------------------------------------------------------

st.divider()

st.caption(
    "FoodDetect AI | Python | PyTorch | "
    "Hugging Face Transformers | "
    "Ultralytics YOLO | Streamlit"
)

st.caption(
    "Developed by Anjar Priandoyo"
)
