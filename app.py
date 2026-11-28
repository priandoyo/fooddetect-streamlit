# ============================================================
# FoodDetect AI
# Food Image Classification using 3 AI Models
# CLIP | YOLO26n-cls | ConvNeXt-Base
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

st.title("🍽️ FoodDetect AI")
st.subheader("AI-Powered Food Image Classification")

st.write(
    "Compare three AI models for food image classification: "
    "CLIP, YOLO26n-cls and ConvNeXt-Base."
)

hardware = "GPU" if torch.cuda.is_available() else "CPU"

device = 0 if torch.cuda.is_available() else -1

torch_device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ------------------------------------------------------------
# 2. Food categories for CLIP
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
# 3. Model statistics
# ------------------------------------------------------------

def get_model_stats(model):

    parameters = list(model.parameters())

    total_parameters = sum(
        p.numel() for p in parameters
    )

    total_bytes = sum(
        p.numel() * p.element_size()
        for p in parameters
    )

    model_size_mb = total_bytes / (1024 * 1024)

    return {
        "parameters": total_parameters,
        "size_mb": model_size_mb
    }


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
        "Weight size is calculated from the loaded model parameters. "
        "It excludes model configuration, tokenizer, and runtime memory."
    )


# ------------------------------------------------------------
# 4. Load CLIP model
# ------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_clip_model():

    start = time.perf_counter()

    model = pipeline(
        "zero-shot-image-classification",
        model="openai/clip-vit-base-patch32",
        device=device
    )

    loading_time = time.perf_counter() - start

    return model, loading_time


# ------------------------------------------------------------
# 5. Load YOLO model
# ------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_yolo_model():

    from ultralytics import YOLO

    start = time.perf_counter()

    model = YOLO("yolo26n-cls.pt")

    loading_time = time.perf_counter() - start

    return model, loading_time


# ------------------------------------------------------------
# 6. Load ConvNeXt model
# ------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_convnext_model():

    import timm

    start = time.perf_counter()

    model = timm.create_model(
        "hf_hub:ulfetozcan/FoodBev_ConvNext_Predictor",
        pretrained=True
    )

    model.eval()
    model.to(torch_device)

    loading_time = time.perf_counter() - start

    return model, loading_time


# ------------------------------------------------------------
# 7. Load AI models
# ------------------------------------------------------------

st.header("1. AI Model Selection")

st.write("Load the models you want to compare.")

col1, col2, col3 = st.columns(3)


with col1:

    st.subheader("CLIP")

    st.caption("Zero-shot classification")

    if st.button("Load CLIP Model"):

        try:

            with st.spinner("Loading CLIP..."):

                model, loading_time = load_clip_model()

            st.session_state["clip_loaded"] = True

            st.success("CLIP successfully loaded!")

        except Exception as e:

            st.error("Unable to load CLIP.")
            st.exception(e)


with col2:

    st.subheader("YOLO26n-cls")

    st.caption("ImageNet classification")

    if st.button("Load YOLO Model"):

        try:

            with st.spinner("Loading YOLO..."):

                model, loading_time = load_yolo_model()

            st.session_state["yolo_loaded"] = True

            st.success("YOLO successfully loaded!")

        except Exception as e:

            st.error("Unable to load YOLO.")
            st.exception(e)


with col3:

    st.subheader("ConvNeXt-Base")

    st.caption("Food-101 classification")

    if st.button("Load ConvNeXt Model"):

        try:

            with st.spinner("Loading ConvNeXt..."):

                model, loading_time = load_convnext_model()

            st.session_state["convnext_loaded"] = True

            st.success("ConvNeXt successfully loaded!")

        except Exception as e:

            st.error("Unable to load ConvNeXt.")
            st.exception(e)


# ------------------------------------------------------------
# 8. Upload image
# ------------------------------------------------------------

st.divider()

st.header("2. Upload Food Image")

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

    st.header("3. AI Classification Results")


    # ========================================================
    # OPTION 1: CLIP
    # ========================================================

    st.subheader("Option 1 — OpenAI CLIP ViT-B/32")

    st.write(
        "Zero-shot image classification using four custom "
        "food descriptions."
    )

    if st.button("Analyze with CLIP"):

        try:

            with st.spinner("CLIP is analyzing the image..."):

                clip_model, loading_time = load_clip_model()

                start = time.perf_counter()

                results = clip_model(
                    image,
                    candidate_labels=FOOD_LABELS
                )

                inference_time = time.perf_counter() - start

            best = results[0]

            predicted_food = FOOD_NAMES[best["label"]]

            st.success(
                f"CLIP Prediction: {predicted_food}"
            )

            show_model_metrics(
                clip_model.model,
                loading_time,
                inference_time
            )

            st.write("**CLIP Top Predictions**")

            for result in results:

                food = FOOD_NAMES[result["label"]]

                score = float(result["score"])

                st.write(
                    f"**{food}** — {score:.2%}"
                )

                st.progress(score)

            st.caption(
                "Model: OpenAI CLIP ViT-B/32 | "
                "Learning: Zero-Shot | "
                "Categories: 4"
            )

        except Exception as e:

            st.error("CLIP classification failed.")

            st.exception(e)


    # ========================================================
    # OPTION 2: YOLO
    # ========================================================

    st.divider()

    st.subheader("Option 2 — YOLO26n-cls")

    st.write(
        "General-purpose image classification using "
        "pretrained ImageNet categories."
    )

    if st.button("Analyze with YOLO"):

        try:

            with st.spinner("YOLO is analyzing the image..."):

                yolo_model, loading_time = load_yolo_model()

                start = time.perf_counter()

                result = yolo_model.predict(
                    image,
                    imgsz=224,
                    verbose=False
                )[0]

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                inference_time = time.perf_counter() - start

            if result.probs is not None:

                top5_ids = result.probs.top5

                top5_scores = result.probs.top5conf

                best_id = int(top5_ids[0])

                best_label = result.names[best_id]

                st.success(
                    f"YOLO Prediction: {best_label}"
                )

                show_model_metrics(
                    yolo_model.model,
                    loading_time,
                    inference_time
                )

                st.write("**YOLO Top 5 Predictions**")

                for class_id, confidence in zip(
                    top5_ids,
                    top5_scores
                ):

                    label = result.names[int(class_id)]

                    score = float(confidence)

                    st.write(
                        f"**{label}** — {score:.2%}"
                    )

                    st.progress(score)

                st.caption(
                    "Model: YOLO26n-cls | "
                    "Learning: Supervised Classification | "
                    "Categories: ImageNet"
                )

            else:

                st.error(
                    "YOLO did not return classification probabilities."
                )

        except Exception as e:

            st.error("YOLO classification failed.")

            st.exception(e)


    # ========================================================
    # OPTION 3: ConvNeXt-Base
    # ========================================================

    st.divider()

    st.subheader("Option 3 — ConvNeXt-Base")

    st.write(
        "Food-specialised image classification using a "
        "ConvNeXt-Base model fine-tuned on Food-101."
    )

    if st.button(
        "Analyze with ConvNeXt-Base",
        type="primary"
    ):

        try:

            import timm

            from timm.data import (
                resolve_model_data_config,
                create_transform
            )

            with st.spinner(
                "ConvNeXt is analyzing the image..."
            ):

                model, loading_time = load_convnext_model()

                # Preprocess image using model configuration

                data_config = resolve_model_data_config(model)

                transform = create_transform(
                    **data_config,
                    is_training=False
                )

                image_tensor = transform(
                    image
                ).unsqueeze(0).to(torch_device)

                # Run inference

                start = time.perf_counter()

                with torch.inference_mode():

                    logits = model(image_tensor)

                    probabilities = torch.softmax(
                        logits,
                        dim=1
                    )

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                inference_time = time.perf_counter() - start

            # Obtain class labels from model metadata

            class_names = model.pretrained_cfg.get(
                "label_names"
            )

            if not class_names:

                raise RuntimeError(
                    "Food-101 class names are missing from "
                    "the model metadata."
                )

            # Get top 5 predictions

            scores, indices = torch.topk(
                probabilities[0],
                k=min(5, probabilities.shape[1])
            )

            best_index = int(indices[0].item())

            best_label = class_names[best_index]

            best_confidence = float(scores[0].item())

            st.success(
                f"ConvNeXt Prediction: {best_label}"
            )

            show_model_metrics(
                model,
                loading_time,
                inference_time
            )

            st.write("**ConvNeXt Top 5 Predictions**")

            for index, score in zip(indices, scores):

                label = class_names[int(index.item())]

                confidence = float(score.item())

                st.write(
                    f"**{label}** — {confidence:.2%}"
                )

                st.progress(confidence)

            st.caption(
                "Model: ConvNeXt-Base | "
                "Learning: Supervised Classification | "
                "Dataset: Food-101 | "
                "Categories: 101"
            )

            st.info(
                "The model card reports 91.65% top-1 accuracy "
                "and 98.47% top-5 accuracy on Food-101 validation "
                "data. These are benchmark results, not guaranteed "
                "accuracy on arbitrary food images."
            )

        except Exception as e:

            st.error(
                "ConvNeXt classification failed."
            )

            st.exception(e)


# ------------------------------------------------------------
# 9. Footer
# ------------------------------------------------------------

st.divider()

st.caption(
    "FoodDetect AI | Python | PyTorch | Hugging Face | "
    "Ultralytics | timm | Streamlit"
)
