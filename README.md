# 🍽️ FoodDetect AI

**AI-Powered Food Image Classification Using Deep Learning**

FoodDetect AI is a lightweight web application built with Python and Streamlit that identifies food images using three different deep learning models: OpenAI CLIP, YOLO26n-cls, and MobileNetV3-Small.

The application allows users to upload a food image, run multiple AI classification models, and compare their predictions, model sizes, parameter counts, loading times, and inference performance.

It demonstrates different approaches to computer vision, including zero-shot learning, supervised image classification, and lightweight neural network architectures.

---

## 🚀 Live Demo

**Try FoodDetect AI:** [Open Live Application](https://fooddetect.streamlit.app/)

**GitHub Repository:** [priandoyo/fooddetect-streamlit](https://github.com/priandoyo/fooddetect-streamlit)

---

## 1. Project Overview

FoodDetect AI demonstrates how different AI architectures can interpret and classify the same food image.

Users can upload an image and independently run three classification models:

| Model | Architecture | Classification Approach |
|---|---|---|
| OpenAI CLIP ViT-B/32 | Vision Transformer | Zero-shot classification |
| YOLO26n-cls | YOLO classification architecture | Supervised classification |
| MobileNetV3-Small | Lightweight CNN | Supervised classification |

Each model produces classification predictions and confidence scores. The application also measures model parameters, parameter storage size, model loading time, and inference time.

### Key Features

- **Image Upload:** Upload food images in JPG, JPEG, and PNG formats.
- **Multiple AI Models:** Compare three different deep learning approaches.
- **Food Classification:** Generate predictions and confidence scores.
- **Top Predictions:** Display multiple candidate classifications where supported.
- **Model Parameters:** Measure the number of parameters in each model.
- **Model Size:** Calculate model parameter storage in MB.
- **Loading Performance:** Measure the time required to load each model.
- **Inference Performance:** Measure the time required to classify an image.
- **Hardware Information:** Identify whether inference is running on CPU or GPU.
- **Interactive Interface:** Use an intuitive Streamlit-based web application.

---

## 2. AI Models

### Model 1 — OpenAI CLIP ViT-B/32

**Zero-Shot Image Classification**

CLIP (Contrastive Language–Image Pre-training) is a vision-language model developed by OpenAI.

Unlike traditional image classifiers, CLIP can compare an image against natural-language descriptions without requiring a dedicated classification model for each category.

In this application, CLIP compares the uploaded image against four predefined food descriptions:

1. Soup
2. Spaghetti
3. Burger
4. Fried Chicken

**Model Information**

| Attribute | Description |
|---|---|
| Model | `openai/clip-vit-base-patch32` |
| Architecture | Vision Transformer |
| Parameters | Approximately 151 million |
| Input | Image and text descriptions |
| Classification | Zero-shot learning |
| Categories | 4 predefined food descriptions |
| Framework | PyTorch / Hugging Face Transformers |

**How It Works**

1. The user uploads a food image.
2. CLIP processes the image using its vision encoder.
3. The model compares the image representation with text descriptions.
4. Similarity scores are calculated.
5. The application displays the highest-scoring food category.

Model reference: [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)

### Model 2 — YOLO26n-cls

**Supervised Image Classification**

YOLO26n-cls is the lightweight classification variant of the YOLO26 model family.

It uses a pretrained classification model to identify objects or image categories based on its learned ImageNet classes.

Unlike the CLIP implementation, YOLO does not compare the image against custom text descriptions.

**Model Information**

| Attribute | Description |
|---|---|
| Model | `yolo26n-cls.pt` |
| Architecture | YOLO26 classification |
| Model size | Nano |
| Input resolution | 224 × 224 |
| Classification | Supervised learning |
| Categories | Pretrained ImageNet classes |
| Framework | PyTorch / Ultralytics |

**How It Works**

1. The user uploads a food image.
2. YOLO preprocesses the image.
3. The image passes through the classification network.
4. The model generates class probabilities.
5. The application displays the top-five predictions.

Model reference: [Ultralytics YOLO](https://docs.ultralytics.com/)

### Model 3 — MobileNetV3-Small

**Lightweight Image Classification**

MobileNetV3-Small is a lightweight convolutional neural network developed for efficient computer vision applications.

It is designed to reduce computational requirements while maintaining useful image classification performance.

This implementation uses pretrained ImageNet weights provided by TorchVision.

**Model Information**

| Attribute | Description |
|---|---|
| Model | MobileNetV3-Small |
| Architecture | Convolutional Neural Network |
| Parameters | Approximately 2.54 million |
| Weight size | Approximately 10 MB in FP32 |
| Input resolution | 224 × 224 |
| Classification | Supervised learning |
| Categories | 1,000 ImageNet classes |
| Framework | PyTorch / TorchVision |

**How It Works**

1. The user uploads a food image.
2. The application preprocesses the image using the official TorchVision transforms.
3. MobileNetV3-Small extracts image features.
4. The classification layer generates probabilities.
5. The application displays the top-five predictions.

Model reference: [TorchVision MobileNetV3-Small](https://pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html)

---

## 3. Model Comparison

The three models demonstrate different approaches to image classification.

| Comparison | CLIP | YOLO26n-cls | MobileNetV3-Small |
|---|---|---|---|
| Architecture | Transformer | YOLO classifier | CNN |
| Parameters | ~151M | Model-dependent | ~2.54M |
| Weight size | Runtime calculated | Runtime calculated | Runtime calculated |
| Pretraining | Large-scale image-text data | ImageNet | ImageNet |
| Learning approach | Zero-shot | Supervised | Supervised |
| Custom text labels | Yes | No | No |
| Output | 4 custom categories | Top 5 classes | Top 5 classes |
| Primary advantage | Flexible classification | Compact general classifier | Very small model |

*Parameter counts are approximate reference figures. The application calculates the actual number of parameters and their storage size from the loaded models.*

**Important:** These models use different classification categories. Their confidence scores are not directly comparable, and the largest model is not necessarily the most accurate for every food image.

---

## 4. Performance Monitoring

FoodDetect AI includes a simple performance monitoring component.

For every model, the application reports:

### 4.1 Model Parameters

The total number of parameters in the neural network.

Parameters represent the numerical values learned during model training.

A larger parameter count generally indicates a more complex model, although it does not guarantee better accuracy.

### 4.2 Model Weight Size

The application calculates parameter storage using:

`Number of parameters × Bytes per parameter`

For example, a model using FP32 weights requires approximately four bytes per parameter.

The application reports the result in megabytes (MB).

This measurement represents parameter tensor storage, not the complete downloaded checkpoint size or total RAM/VRAM consumption.

### 4.3 Model Loading Time

The time required to initialise and load the model.

This includes downloading model weights when they are not already cached.

Subsequent loads may be significantly faster because Streamlit caches the models.

### 4.4 Inference Time

The time required for the model to process one image and generate classification results.

The application uses Python's `time.perf_counter()` to measure execution time and synchronises GPU operations when applicable.

### 4.5 Hardware

The application identifies the available execution hardware:

- CPU
- GPU (when CUDA is available)

---

## 5. System Architecture

The application follows a simple image classification workflow.

```mermaid
flowchart TD
    A[User Uploads Food Image] --> B[Streamlit Application]
    B --> C{Select AI Model}
    C --> D[OpenAI CLIP]
    C --> E[YOLO26n-cls]
    C --> F[MobileNetV3-Small]
    D --> G[Classification Results]
    E --> G
    F --> G
    G --> H[Top Predictions]
    G --> I[Confidence Scores]
    G --> J[Model Parameters]
    G --> K[Model Size]
    G --> L[Loading and Inference Time]
    H --> M[Performance Dashboard]
    I --> M
    J --> M
    K --> M
    L --> M
```

### Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | CLIP model integration |
| Ultralytics | YOLO classification |
| TorchVision | MobileNetV3-Small |
| Pillow | Image processing |
| CUDA | Optional GPU acceleration |

---

## 6. Installation

### Prerequisites

- Python 3.10 or later
- pip
- Internet connection for downloading pretrained models

### Step 1 — Clone the Repository

```bash
git clone https://github.com/priandoyo/fooddetect-streamlit.git

cd fooddetect-streamlit
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Run the Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## 7. Dependencies

The project uses the following Python packages.

```text
streamlit
torch
torchvision
transformers
pillow
safetensors
ultralytics
opencv-python-headless
```

These dependencies provide the application interface, image processing, deep learning inference, and pretrained model integration.

For reproducible deployments, package versions can be pinned after validating the application in the target environment.

---

## 8. How to Use

1. Open the FoodDetect AI application.
2. Select the AI model you want to test.
3. Load the model.
4. Upload a food image.
5. Select the classification option.
6. Review the predicted food category.
7. Examine the confidence scores.
8. Compare model parameters, weight size, loading time, and inference time.

Users can test all three models using the same uploaded image.

---

## 9. Deployment

FoodDetect AI is designed to run as a Streamlit web application.

The project can be deployed using [Streamlit Community Cloud](https://share.streamlit.io/).

### Deployment Steps

1. Push the project to GitHub.
2. Open Streamlit Community Cloud.
3. Connect your GitHub account.
4. Select the `fooddetect-streamlit` repository.
5. Select `app.py` as the application entry point.
6. Deploy the application.

Streamlit Cloud will install dependencies from `requirements.txt` and run the application.

**Note:** Initial model downloads can take time. Available memory and CPU resources also affect model loading and inference performance. GPU acceleration is optional and depends on the deployment environment.

---

## 10. Limitations

FoodDetect AI is an educational demonstration rather than a production-grade food recognition system.

Some limitations include:

- CLIP is restricted to the four predefined food descriptions in this implementation.
- YOLO26n-cls uses its pretrained classification categories.
- MobileNetV3-Small uses ImageNet categories rather than a food-specific dataset.
- Some Indonesian dishes may not be recognised correctly.
- Confidence scores do not necessarily represent calibrated probabilities.
- The models use different label sets, making direct accuracy comparisons inappropriate.
- Inference time depends on hardware, model caching, and application environment.

For improved food recognition, the models can be fine-tuned using a dedicated food image dataset.

---

## 11. Future Development

Potential enhancements include:

- Fine-tuning MobileNetV3-Small using Food-101.
- Adding Indonesian food categories.
- Implementing a food image dataset for model evaluation.
- Comparing accuracy, precision, recall, and F1-score.
- Adding confusion matrices.
- Supporting batch image classification.
- Adding food description and ingredient recognition.
- Implementing food object detection.
- Developing nutritional information and food analysis features.

---

## 12. Learning Objectives

This project demonstrates several important computer science and AI concepts:

1. Computer vision and image classification.
2. Convolutional Neural Networks (CNN).
3. Vision Transformers.
4. Zero-shot learning.
5. Transfer learning and pretrained models.
6. Model complexity and parameter estimation.
7. AI inference performance.
8. Model deployment and application integration.

It also illustrates an important principle in AI engineering: choosing a model involves balancing accuracy, model complexity, computational requirements, and deployment constraints.

---

## 13. References

- [OpenAI CLIP](https://huggingface.co/openai/clip-vit-base-patch32)
- [Ultralytics YOLO](https://docs.ultralytics.com/)
- [TorchVision MobileNetV3-Small](https://pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html)
- [PyTorch](https://pytorch.org/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Streamlit](https://docs.streamlit.io/)

---

## Author

**Anjar Priandoyo**

GitHub: [@priandoyo](https://github.com/priandoyo)

---

*FoodDetect AI — Exploring Computer Vision Through Multiple Deep Learning Architectures.*
