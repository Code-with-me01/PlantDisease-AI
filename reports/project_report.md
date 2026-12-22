# Automated Plant Disease Detection Using Deep Learning and Cloud Deployment

## 1. Executive Summary & Problem Statement
Plant diseases threaten crop yields and global food security, while manual field inspection is slow, labor-intensive, and error-prone. **PlantDisease-AI** delivers a lightweight, explainable deep learning web application that classifies plant leaf conditions in real time from user-uploaded images, highlights infected leaf regions using **Grad-CAM**, and provides immediate, actionable treatment and prevention recommendations.

### Business Use Cases
- **Farmers:** Upload leaf photos via desktop or mobile browser for instant disease screening and treatment steps.
- **Agri-Tech Startups:** Embed fast, low-latency (<3 ms/image on GPU) crop health inference into advisory tools.
- **Educational Use:** Demonstrate CNN vs. transfer learning, precision-recall analysis, and Grad-CAM explainability in precision agriculture.
- **Local Communities:** Enable accessible, low-cost disease triage using lightweight pretrained models deployable on cloud free tiers or Docker.

---

## 2. Dataset & Preprocessing
- **Source:** PlantVillage Dataset (`emmarex/plantdisease` via Kaggle)
- **Dataset Size:** **20,638** unique labeled leaf images across **15** crop/disease categories (Bell Pepper, Potato, and Tomato healthy & diseased foliage). *(The pipeline and recommendation engine also support all 38 standard PlantVillage classes if pointed to the full 38-class root.)*
- **Stratified Splits (seed = 42):**
  - **Training:** 14,444 images (70%)
  - **Validation:** 3,097 images (15%)
  - **Test (Held-Out):** 3,097 images (15%)
- **Preprocessing & Augmentation (`utils/data_prep.py`):**
  - Fixed input resolution of **224 × 224** RGB.
  - Pixel normalization to `[0, 1]` followed by ImageNet standardization (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`).
  - Training-only augmentation: random resized crop (`scale=(0.8, 1.0)`), horizontal flip (`p=0.5`), vertical flip (`p=0.25`), random rotation (`±25°`), and color jitter (brightness/contrast/saturation/hue).

---

## 3. Methodology & Model Development
Three architectures were implemented in `utils/models.py` and trained on an **NVIDIA GeForce RTX 2050** (PyTorch `2.14.1+cu126`, mixed precision AMP, `CrossEntropyLoss(label_smoothing=0.05)`, AdamW, CosineAnnealingLR):

1. **Baseline CNN (`baseline_cnn`):** Custom 4-block Conv2d + BatchNorm + ReLU + MaxPool + AdaptiveAvgPool + Dropout classifier trained from scratch for 6 epochs (`lr=3e-4`).
2. **EfficientNet-B0 (`efficientnet_b0`):** ImageNet-pretrained transfer learning model trained in two stages: 2 warmup epochs with frozen backbone (`lr=1e-3`) followed by 4 end-to-end fine-tuning epochs (`lr=3e-4`).
3. **ResNet50 (`resnet50`):** ImageNet-pretrained residual network trained with the same 2-stage warmup + fine-tuning schedule.

Trained checkpoints (`.pt`) and metadata sidecars (`.json`) are stored separately in `models/` for clean deployment decoupling.

---

## 4. Evaluation Results (Held-Out Test Split: 3,097 Images)

| Model Architecture | Checkpoint Size | Best Val Acc | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Avg GPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline CNN** | 1.7 MB | 89.67% | 90.41% | 84.71% | 83.43% | 83.63% | 1.33 ms/img |
| **EfficientNet-B0** *(Recommended)* | 16.4 MB | 99.77% | **99.90%** | **99.94%** | **99.89%** | **99.91%** | 2.29 ms/img |
| **ResNet50** | 94.5 MB | **99.90%** | 99.77% | 99.81% | 99.80% | 99.80% | 4.70 ms/img |

### Key Findings
- **Transfer learning outperformed the baseline CNN by +9.49 percentage points** in test accuracy (99.90% vs. 90.41%) and eliminated the baseline's weakness on minority classes such as `Potato___healthy` (23 test samples: 0.00% F1 on Baseline CNN vs. **100.00% F1** on both EfficientNet-B0 and ResNet50).
- **EfficientNet-B0** achieved **3,094 / 3,097** exact test predictions (99.90% accuracy) while being **~5.7× smaller** and **~2× faster** than ResNet50, making it the optimal default model for cloud deployment.
- **Grad-CAM Explainability (`utils/gradcam.py`):** Attention heatmaps consistently localize necrotic lesions, concentric blight rings, and chlorotic spots rather than image backgrounds.

### Generated Artifacts (`results/`)
- `results/training_curves.png`
- `results/confusion_matrix_baseline_cnn.png`, `results/confusion_matrix_efficientnet_b0.png`, `results/confusion_matrix_resnet50.png`
- `results/gradcam_samples_baseline_cnn.png`, `results/gradcam_samples_efficientnet_b0.png`, `results/gradcam_samples_resnet50.png`
- `results/metrics_*.json` and `results/classification_report_*.txt`

---

## 5. Web Application & Cloud Deployment
- **Interactive Web App (`app/streamlit_app.py`):**
  - Drag-and-drop image upload, camera capture, and one-click sample leaf selector.
  - Real-time disease prediction, confidence score, severity pill, latency metric (`ms`), Top-K probability chart, adjustable Grad-CAM overlay, and actionable chemical/organic/preventive guidance (`utils/recommendations.py`).
  - Integrated Benchmarks tab and searchable Disease Knowledge Base tab.
- **Deployment Targets:**
  - **Streamlit Community Cloud:** Ready via `requirements.txt`, `.streamlit/config.toml`, and `app/streamlit_app.py`.
  - **Docker:** Containerized via `Dockerfile` and `.dockerignore` on port `8501`.

---

## 6. Project Timeline & Milestones

| Phase | Milestone | Deliverable | Target Window | Status |
|---|---|---|---|---|
| **Phase 1** | Dataset Acquisition & EDA | `utils/data_prep.py`, stratified splits, sample test set | Week 1 (Days 1–2) | Completed |
| **Phase 2** | Baseline CNN & Transfer Learning | `utils/models.py`, `utils/train.py`, saved `.pt` checkpoints | Week 1 (Days 3–5) | Completed |
| **Phase 3** | Evaluation & Explainability | `utils/evaluate.py`, `utils/gradcam.py`, confusion matrices & Grad-CAM | Week 2 (Days 6–8) | Completed |
| **Phase 4** | Web App & Recommendations | `app/streamlit_app.py`, `utils/recommendations.py` | Week 2 (Days 9–11) | Completed |
| **Phase 5** | Cloud Deployment & Documentation | `Dockerfile`, `requirements.txt`, `README.md`, `reports/project_report.md` | Week 2 (Days 12–14) | Completed |
