# 🌿 PlantDisease-AI

Automated Plant Disease Detection using **PyTorch Deep Learning (Baseline CNN, EfficientNet-B0, ResNet50)**, **Grad-CAM Explainability**, and an interactive **Streamlit** web application ready for cloud deployment.

## Highlights & Observed Benchmarks
Evaluated on **3,097 held-out test images** (15 PlantVillage classes; 20,638 total images):

| Model | Test Accuracy | Macro F1 | Avg Latency (RTX 2050) | Checkpoint Size |
|---|---:|---:|---:|---:|
| `efficientnet_b0` *(Default)* | **99.90%** | **99.91%** | 2.29 ms/img | 16.4 MB |
| `resnet50` | **99.77%** | **99.80%** | 4.70 ms/img | 94.5 MB |
| `baseline_cnn` | **90.41%** | **83.63%** | 1.33 ms/img | 1.7 MB |

## Project Structure
```text
PlantDisease-AI/
├── app/
│   └── streamlit_app.py        # Interactive Streamlit web application
├── assets/
│   └── samples/                # Sample leaf images for instant testing
├── data/
│   └── dataset_summary.json    # Class distribution and split statistics
├── models/
│   ├── efficientnet_b0_best.pt # Saved inference checkpoints + JSON metadata
│   ├── resnet50_best.pt
│   └── baseline_cnn_best.pt
├── notebooks/
│   └── 01_eda_and_training.ipynb
├── reports/
│   └── project_report.md       # Full project documentation & timeline
├── results/                    # Confusion matrices, training curves, Grad-CAM grids
├── utils/
│   ├── data_prep.py            # Kaggle download, augmentation & stratified splits
│   ├── evaluate.py             # Test metrics, confusion matrix & Grad-CAM gallery
│   ├── gradcam.py              # Grad-CAM hooks & heatmap overlay
│   ├── models.py               # BaselineCNN, EfficientNet-B0, ResNet50, VGG16
│   ├── recommendations.py      # Agronomic advice for 38 PlantVillage classes
│   └── train.py                # Mixed-precision training & two-stage fine-tuning
├── .streamlit/config.toml
├── Dockerfile
└── requirements.txt
```

## Where to Start (Quickstart)

### 1. Run the Web App Locally (Trained Models Already Included)
```powershell
# Launch Streamlit using the venv Python interpreter
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```
Then open **http://localhost:8501** in your browser. You can upload your own leaf photo or pick any sample image from the built-in selector to view real-time predictions, confidence scores, Grad-CAM heatmaps, and treatment recommendations.

### 2. Re-run Data Preparation, Training, or Evaluation (Optional)
```powershell
# Download PlantVillage & create stratified train/val/test splits
python -m utils.data_prep --dataset emmarex/plantdisease

# Train models (supports baseline_cnn, efficientnet_b0, resnet50, vgg16)
python -m utils.train --arch efficientnet_b0 --epochs 6 --freeze-epochs 2

# Evaluate on test split & generate confusion matrix + Grad-CAM gallery
python -m utils.evaluate --checkpoint models/efficientnet_b0_best.pt
```

### 3. Deploy to Cloud
- **Streamlit Community Cloud:** Push this repository to GitHub, connect it at [share.streamlit.io](https://share.streamlit.io), and set the main file path to `app/streamlit_app.py`.
- **Docker:**
  ```bash
  docker build -t plantdisease-ai .
  docker run -p 8501:8501 plantdisease-ai
  ```

For full methodology, metrics, and milestone timeline, see [reports/project_report.md](reports/project_report.md).
