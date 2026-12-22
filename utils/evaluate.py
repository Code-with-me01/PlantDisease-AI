"""Model evaluation, classification report, confusion matrix, and Grad-CAM gallery generation."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from PIL import Image

from utils.data_prep import create_dataloaders, preprocess_single_image
from utils.gradcam import GradCAM, overlay_heatmap
from utils.models import get_target_layer, load_checkpoint
from utils.recommendations import format_display_name


def _compute_metrics_from_cm(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
) -> tuple[np.ndarray, float, dict[str, Any], str]:
    """Compute confusion matrix, accuracy, macro/weighted P/R/F1, and formatted report."""
    n_cls = len(class_names)
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    total = int(cm.sum())
    acc = float(np.trace(cm) / max(total, 1))

    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    support = cm.sum(axis=1).astype(np.int64)

    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)

    report_dict: dict[str, Any] = {}
    lines = [f"{'Class':<48} {'Precision':>9} {'Recall':>9} {'F1-Score':>9} {'Support':>9}", "-" * 88]
    for idx, name in enumerate(class_names):
        report_dict[name] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1-score": float(f1[idx]),
            "support": int(support[idx]),
        }
        lines.append(
            f"{name:<48} {prec[idx]:>9.4f} {rec[idx]:>9.4f} {f1[idx]:>9.4f} {int(support[idx]):>9d}"
        )

    p_macro, r_macro, f1_macro = float(prec.mean()), float(rec.mean()), float(f1.mean())
    weights = support / max(total, 1)
    p_weighted = float((prec * weights).sum())
    r_weighted = float((rec * weights).sum())
    f1_weighted = float((f1 * weights).sum())

    report_dict["accuracy"] = acc
    report_dict["macro avg"] = {"precision": p_macro, "recall": r_macro, "f1-score": f1_macro, "support": total}
    report_dict["weighted avg"] = {
        "precision": p_weighted,
        "recall": r_weighted,
        "f1-score": f1_weighted,
        "support": total,
    }
    lines.append("-" * 88)
    lines.append(f"{'accuracy':<48} {'':>9} {'':>9} {acc:>9.4f} {total:>9d}")
    lines.append(f"{'macro avg':<48} {p_macro:>9.4f} {r_macro:>9.4f} {f1_macro:>9.4f} {total:>9d}")
    lines.append(f"{'weighted avg':<48} {p_weighted:>9.4f} {r_weighted:>9.4f} {f1_weighted:>9.4f} {total:>9d}")

    return cm, acc, report_dict, "\n".join(lines)


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    manifest_path: str | Path = "data/splits_manifest.csv",
    results_dir: str | Path = "results",
    batch_size: int = 32,
    num_workers: int = 2,
) -> dict[str, Any]:
    """Evaluate a saved model on the held-out test split and save metrics + confusion matrix."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(checkpoint_path, device=device)
    arch = ckpt["arch"]
    class_names = ckpt["class_names"]
    image_size = int(ckpt.get("image_size", 224))

    loaders, _, _ = create_dataloaders(
        manifest_path=manifest_path,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    test_loader = loaders["test"]

    all_preds: list[int] = []
    all_targets: list[int] = []
    latencies_ms: list[float] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            t0 = time.perf_counter()
            logits = model(images)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms / max(images.size(0), 1))

            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(labels.tolist())

    cm, acc, report_dict, report_text = _compute_metrics_from_cm(all_targets, all_preds, class_names)
    p_macro = report_dict["macro avg"]["precision"]
    r_macro = report_dict["macro avg"]["recall"]
    f1_macro = report_dict["macro avg"]["f1-score"]
    p_weighted = report_dict["weighted avg"]["precision"]
    r_weighted = report_dict["weighted avg"]["recall"]
    f1_weighted = report_dict["weighted avg"]["f1-score"]

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_payload = {
        "arch": arch,
        "checkpoint": str(checkpoint_path),
        "test_samples": len(all_targets),
        "accuracy": round(acc, 5),
        "precision_macro": round(float(p_macro), 5),
        "recall_macro": round(float(r_macro), 5),
        "f1_macro": round(float(f1_macro), 5),
        "precision_weighted": round(float(p_weighted), 5),
        "recall_weighted": round(float(r_weighted), 5),
        "f1_weighted": round(float(f1_weighted), 5),
        "avg_latency_ms_per_image": round(float(np.mean(latencies_ms)), 3),
        "per_class_report": report_dict,
    }
    (out_dir / f"metrics_{arch}.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    (out_dir / f"classification_report_{arch}.txt").write_text(report_text, encoding="utf-8")

    # Save Confusion Matrix plot
    display_labels = [format_display_name(c) for c in class_names]
    fig_size = max(10, int(len(class_names) * 0.55))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    sns.heatmap(
        cm,
        annot=(len(class_names) <= 20),
        fmt="d",
        cmap="YlGn",
        xticklabels=display_labels,
        yticklabels=display_labels,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {arch} (Test Accuracy: {acc*100:.2f}%)", fontsize=13, pad=12)
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    cm_path = out_dir / f"confusion_matrix_{arch}.png"
    fig.savefig(cm_path, dpi=180)
    plt.close(fig)

    print(f"[{arch}] Test Accuracy={acc*100:.2f}% | Macro F1={f1_macro*100:.2f}% | Avg Latency={np.mean(latencies_ms):.2f} ms/img")
    return metrics_payload


def plot_training_curves(results_dir: str | Path = "results") -> Path | None:
    """Plot training & validation accuracy/loss curves across all saved history_*.json files."""
    res_dir = Path(results_dir)
    history_files = sorted(res_dir.glob("history_*.json"))
    if not history_files:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for hf in history_files:
        data = json.loads(hf.read_text(encoding="utf-8"))
        arch = data["arch"]
        hist = data["history"]
        epochs = [h["epoch"] for h in hist]
        axes[0].plot(epochs, [h["train_acc"] * 100 for h in hist], linestyle="--", label=f"{arch} train")
        axes[0].plot(epochs, [h["val_acc"] * 100 for h in hist], marker="o", label=f"{arch} val")
        axes[1].plot(epochs, [h["train_loss"] for h in hist], linestyle="--", label=f"{arch} train")
        axes[1].plot(epochs, [h["val_loss"] for h in hist], marker="o", label=f"{arch} val")

    axes[0].set_title("Accuracy per Epoch (%)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Cross-Entropy Loss per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    out_path = res_dir / "training_curves.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def generate_gradcam_gallery(
    checkpoint_path: str | Path,
    manifest_path: str | Path = "data/splits_manifest.csv",
    results_dir: str | Path = "results",
    num_samples: int = 6,
) -> Path:
    """Create a grid visualization of Original Leaf vs Grad-CAM Overlay on test samples."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(checkpoint_path, device=device)
    arch = ckpt["arch"]
    class_names = ckpt["class_names"]
    image_size = int(ckpt.get("image_size", 224))

    target_layer = get_target_layer(model, arch)
    gradcam = GradCAM(model, target_layer)

    # Gather 1 test sample from distinct classes
    by_class: dict[str, str] = {}
    with Path(manifest_path).open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] == "test" and row["class_name"] not in by_class:
                by_class[row["class_name"]] = row["filepath"]

    classes = sorted(by_class.keys())
    step = max(1, len(classes) // num_samples)
    chosen = classes[::step][:num_samples]

    fig, axes = plt.subplots(len(chosen), 3, figsize=(11, 3.2 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    try:
        for row_idx, cls_name in enumerate(chosen):
            img_path = by_class[cls_name]
            with Image.open(img_path) as im:
                orig = im.convert("RGB").resize((image_size, image_size))

            tensor = preprocess_single_image(orig, image_size=image_size).to(device)
            heatmap, pred_idx, probs = gradcam.generate(tensor)
            heatmap_img, overlay_img = overlay_heatmap(orig, heatmap, alpha=0.45)

            pred_label = format_display_name(class_names[pred_idx])
            true_label = format_display_name(cls_name)
            conf = float(probs[pred_idx].item()) * 100.0

            axes[row_idx, 0].imshow(orig)
            axes[row_idx, 0].set_title(f"True: {true_label}", fontsize=9)
            axes[row_idx, 0].axis("off")

            axes[row_idx, 1].imshow(heatmap_img)
            axes[row_idx, 1].set_title("Grad-CAM Attention", fontsize=9)
            axes[row_idx, 1].axis("off")

            axes[row_idx, 2].imshow(overlay_img)
            axes[row_idx, 2].set_title(f"Pred: {pred_label} ({conf:.1f}%)", fontsize=9)
            axes[row_idx, 2].axis("off")
    finally:
        gradcam.remove_hooks()

    plt.suptitle(f"Grad-CAM Explainability — {arch}", fontsize=13, y=1.01)
    plt.tight_layout()
    out_path = Path(results_dir) / f"gradcam_samples_{arch}.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained plant disease model.")
    parser.add_argument("--checkpoint", required=True, help="Path to saved .pt checkpoint.")
    parser.add_argument("--manifest", default="data/splits_manifest.csv")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        results_dir=args.results_dir,
        batch_size=args.batch_size,
    )
    plot_training_curves(results_dir=args.results_dir)
    generate_gradcam_gallery(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
