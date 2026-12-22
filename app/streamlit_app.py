"""Interactive Streamlit web application for real-time plant disease detection and Grad-CAM."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

# Ensure project root is on sys.path when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_prep import preprocess_single_image
from utils.gradcam import GradCAM, overlay_heatmap
from utils.models import get_target_layer, load_checkpoint
from utils.recommendations import format_display_name, get_recommendation

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
SAMPLES_DIR = PROJECT_ROOT / "assets" / "samples"

st.set_page_config(
    page_title="PlantDisease-AI | Leaf Diagnostics",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .status-pill {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
        margin-bottom: 0.5rem;
    }
    .pill-healthy { background-color: #D1FAE5; color: #065F46; border: 1px solid #6EE7B7; }
    .pill-disease { background-color: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
    .rec-card {
        background-color: #FFFFFF;
        border-left: 5px solid #2E7D32;
        padding: 1rem 1.25rem;
        border-radius: 0.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        margin-top: 0.75rem;
    }
    .rec-card-alert {
        border-left-color: #C62828;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def discover_checkpoints() -> list[Path]:
    """Find available .pt checkpoints, placing transfer learning models ahead of baseline."""
    if not MODELS_DIR.exists():
        return []
    ckpts = sorted(MODELS_DIR.glob("*.pt"))
    priority = {"efficientnet_b0_best.pt": 0, "resnet50_best.pt": 1, "vgg16_best.pt": 2, "baseline_cnn_best.pt": 3}
    ckpts.sort(key=lambda p: priority.get(p.name, 99))
    return ckpts


@st.cache_resource(show_spinner="Loading deep learning model...")
def get_cached_model(ckpt_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(ckpt_path, device=device)
    return model, ckpt, device


def predict_with_gradcam(
    image: Image.Image,
    model: torch.nn.Module,
    arch: str,
    class_names: list[str],
    image_size: int,
    device: torch.device,
    alpha: float = 0.45,
) -> dict:
    """Run forward inference + Grad-CAM attention visualization and measure latency."""
    tensor = preprocess_single_image(image, image_size=image_size).to(device)
    target_layer = get_target_layer(model, arch)
    gradcam = GradCAM(model, target_layer)

    t0 = time.perf_counter()
    try:
        heatmap, pred_idx, probs = gradcam.generate(tensor)
    finally:
        gradcam.remove_hooks()
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    heatmap_img, overlay_img = overlay_heatmap(image.convert("RGB"), heatmap, alpha=alpha)
    probs_cpu = probs.cpu().numpy()

    return {
        "pred_idx": pred_idx,
        "pred_raw": class_names[pred_idx],
        "confidence": float(probs_cpu[pred_idx]),
        "probs": probs_cpu,
        "heatmap_img": heatmap_img,
        "overlay_img": overlay_img,
        "latency_ms": latency_ms,
    }


def load_saved_metrics() -> list[dict]:
    if not RESULTS_DIR.exists():
        return []
    metrics = []
    for path in sorted(RESULTS_DIR.glob("metrics_*.json")):
        try:
            metrics.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return metrics


def main() -> None:
    st.title("🌿 PlantDisease-AI: Automated Leaf Disease Detection")
    st.caption(
        "Real-time plant pathology screening powered by PyTorch Transfer Learning, Grad-CAM explainability, and actionable agronomic guidance."
    )

    checkpoints = discover_checkpoints()
    if not checkpoints:
        st.error(
            "No trained model checkpoints found in `models/`. Run `python -m utils.data_prep` and `python -m utils.train` first."
        )
        st.stop()

    with st.sidebar:
        st.header("Model & Display Settings")
        ckpt_labels = {p.name: p for p in checkpoints}
        selected_name = st.selectbox("Select Trained Model", options=list(ckpt_labels.keys()))
        selected_ckpt = ckpts_path = ckpt_labels[selected_name]

        model, ckpt_meta, device = get_cached_model(str(selected_ckpt))
        arch = ckpt_meta["arch"]
        class_names: list[str] = ckpt_meta["class_names"]
        image_size = int(ckpt_meta.get("image_size", 224))
        saved_val_acc = ckpt_meta.get("metrics", {}).get("best_val_acc")

        st.markdown(f"**Architecture:** `{arch}`")
        st.markdown(f"**Classes:** `{len(class_names)}`")
        st.markdown(f"**Compute Device:** `{device.type.upper()}`")
        if saved_val_acc is not None:
            st.markdown(f"**Best Val Accuracy:** `{saved_val_acc * 100:.2f}%`")

        st.divider()
        alpha = st.slider("Grad-CAM Overlay Opacity", min_value=0.15, max_value=0.80, value=0.45, step=0.05)
        top_k = st.slider("Top-K Predictions", min_value=3, max_value=min(8, len(class_names)), value=min(5, len(class_names)))

        st.divider()
        st.info(
            "Tip: Upload a clear, well-lit photo of a single leaf against a neutral background for highest accuracy."
        )

    tab_diag, tab_bench, tab_guide = st.tabs(
        ["🔍 Diagnose Leaf", "📊 Model Evaluation & Benchmarks", "📘 Disease Knowledge Base"]
    )

    with tab_diag:
        col_input, col_sample = st.columns([2, 1])
        with col_input:
            uploaded = st.file_uploader(
                "Upload a plant leaf image (JPG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
            )
            with st.expander("Or capture with device camera"):
                camera_file = st.camera_input("Take a leaf photo")

        sample_files = sorted(SAMPLES_DIR.glob("*.*")) if SAMPLES_DIR.exists() else []
        with col_sample:
            sample_options = ["None (use uploaded image)"] + [p.name for p in sample_files]
            chosen_sample = st.selectbox("Or test with a sample leaf", options=sample_options)

        active_image: Image.Image | None = None
        image_source_label = ""
        if uploaded is not None:
            active_image = Image.open(uploaded).convert("RGB")
            image_source_label = f"Uploaded: `{uploaded.name}`"
        elif camera_file is not None:
            active_image = Image.open(camera_file).convert("RGB")
            image_source_label = "Camera Capture"
        elif chosen_sample != "None (use uploaded image)":
            sample_path = SAMPLES_DIR / chosen_sample
            active_image = Image.open(sample_path).convert("RGB")
            image_source_label = f"Sample Test Image: `{chosen_sample}`"

        if active_image is None:
            st.info("Upload a leaf image or select a sample leaf on the right to run real-time diagnosis.")
        else:
            result = predict_with_gradcam(
                image=active_image,
                model=model,
                arch=arch,
                class_names=class_names,
                image_size=image_size,
                device=device,
                alpha=alpha,
            )
            rec = get_recommendation(result["pred_raw"])
            display_name = format_display_name(result["pred_raw"])
            conf_pct = result["confidence"] * 100.0

            st.markdown(f"**Input:** {image_source_label}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Detected Condition", f"{rec['crop']}: {rec['disease']}")
            m2.metric("Confidence", f"{conf_pct:.2f}%")
            m3.metric("Severity", rec["severity"])
            m4.metric("Inference Latency", f"{result['latency_ms']:.1f} ms")

            pill_cls = "pill-healthy" if rec["is_healthy"] else "pill-disease"
            pill_txt = "✅ Healthy Foliage" if rec["is_healthy"] else f"⚠️ Disease Detected — {rec['severity']} Risk"
            card_cls = "rec-card" if rec["is_healthy"] else "rec-card rec-card-alert"

            st.markdown(f'<span class="status-pill {pill_cls}">{pill_txt}</span>', unsafe_allow_html=True)
            st.progress(min(max(result["confidence"], 0.0), 1.0))

            st.markdown(
                f"""
                <div class="{card_cls}">
                    <strong>Detected: {display_name}</strong> &rarr; <strong>Suggested Action:</strong> {rec["action"]}<br><br>
                    <strong>Causal Agent:</strong> {rec["pathogen"]}<br>
                    <strong>Typical Symptoms:</strong> {rec["symptoms"]}<br>
                    <strong>Organic / Cultural Remedy:</strong> {rec["organic_remedy"]}<br>
                    <strong>Prevention:</strong> {rec["prevention"]}
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.subheader("Visual Explainability (Grad-CAM)")
            v1, v2, v3 = st.columns(3)
            with v1:
                st.image(active_image, caption="Original Leaf Image", use_container_width=True)
            with v2:
                st.image(result["heatmap_img"], caption="Grad-CAM Attention Heatmap", use_container_width=True)
            with v3:
                st.image(result["overlay_img"], caption="Highlighted Lesion Regions (Overlay)", use_container_width=True)

            st.subheader(f"Top-{top_k} Class Probabilities")
            probs_series = pd.Series(result["probs"], index=[format_display_name(c) for c in class_names])
            top_df = (
                probs_series.sort_values(ascending=False)
                .head(top_k)
                .mul(100.0)
                .round(2)
                .rename("Confidence (%)")
                .to_frame()
            )
            st.bar_chart(top_df)

    with tab_bench:
        st.subheader("Evaluated Model Comparison (Held-Out Test Split)")
        all_metrics = load_saved_metrics()
        if not all_metrics:
            st.info("No evaluation metrics found yet. Run `python -m utils.evaluate --checkpoint <path>` to generate reports.")
        else:
            summary_rows = [
                {
                    "Architecture": m["arch"],
                    "Test Samples": m["test_samples"],
                    "Accuracy (%)": round(m["accuracy"] * 100, 2),
                    "Macro Precision (%)": round(m["precision_macro"] * 100, 2),
                    "Macro Recall (%)": round(m["recall_macro"] * 100, 2),
                    "Macro F1 (%)": round(m["f1_macro"] * 100, 2),
                    "Avg Latency (ms/img)": m["avg_latency_ms_per_image"],
                }
                for m in all_metrics
            ]
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        curves_path = RESULTS_DIR / "training_curves.png"
        if curves_path.exists():
            st.subheader("Training & Validation Curves")
            st.image(str(curves_path), use_container_width=True)

        cm_files = sorted(RESULTS_DIR.glob("confusion_matrix_*.png")) if RESULTS_DIR.exists() else []
        if cm_files:
            st.subheader("Confusion Matrix")
            cm_choice = st.selectbox("Select model confusion matrix", options=[p.name for p in cm_files])
            st.image(str(RESULTS_DIR / cm_choice), use_container_width=True)

        gc_files = sorted(RESULTS_DIR.glob("gradcam_samples_*.png")) if RESULTS_DIR.exists() else []
        if gc_files:
            st.subheader("Test Set Grad-CAM Attention Gallery")
            gc_choice = st.selectbox("Select Grad-CAM gallery", options=[p.name for p in gc_files])
            st.image(str(RESULTS_DIR / gc_choice), use_container_width=True)

    with tab_guide:
        st.subheader("Supported Crop Conditions & Treatment Reference")
        query = st.text_input("Filter by crop or disease name", placeholder="e.g., Tomato, Blight, Healthy...")
        rows = []
        for cls in class_names:
            info = get_recommendation(cls)
            rows.append(
                {
                    "Crop": info["crop"],
                    "Condition": info["disease"],
                    "Severity": info["severity"],
                    "Pathogen": info["pathogen"],
                    "Recommended Action": info["action"],
                }
            )
        guide_df = pd.DataFrame(rows)
        if query.strip():
            mask = guide_df.apply(lambda col: col.astype(str).str.contains(query.strip(), case=False, na=False)).any(axis=1)
            guide_df = guide_df[mask]
        st.dataframe(guide_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
