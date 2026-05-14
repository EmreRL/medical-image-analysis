"""Visualization utilities for the parallel search training experiment."""

from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import torch

# ── Palette ───────────────────────────────────────────────────────────────────
MODEL_COLORS = ["#E63946", "#2A9D8F", "#E9C46A"]   # red, teal, yellow
BASELINE_COLOR = "#6C757D"                           # grey
WINNER_COLOR = "#457B9D"                             # steel blue
PHASE_BG = "#F0F4F8"                                 # warmup shading


# ── 1. Training Race ──────────────────────────────────────────────────────────

def plot_training_race(
    history: dict,
    warmup_epochs: int = 10,
    threshold: float = 0.75,
    label_fraction: float = 1.0,
    winner_idx: Optional[int] = None,
    save_path: Optional[str] = None,
):
    """
    Dice curves for all 3 models over epochs.
    Warmup region shaded, threshold drawn, winner highlighted.
    """
    fig, ax = plt.subplots(figsize=(11, 5))

    n_epochs = len(next(iter(history.values()))["dice"])

    # Warmup shading
    ax.axvspan(0, min(warmup_epochs, n_epochs), color=PHASE_BG, zorder=0, label="Warmup")

    # Threshold line
    ax.axhline(threshold, color="#999", linestyle="--", linewidth=1.2, label=f"Threshold ({threshold})")

    for i, (idx, h) in enumerate(history.items()):
        dice = h["dice"]
        epochs = list(range(len(dice)))
        lw = 2.8 if idx == winner_idx else 1.6
        alpha = 1.0 if idx == winner_idx else 0.65
        zorder = 3 if idx == winner_idx else 2
        label = f"Model {i}" + (" ★ winner" if idx == winner_idx else "")
        ax.plot(epochs, dice, color=MODEL_COLORS[i % len(MODEL_COLORS)],
                linewidth=lw, alpha=alpha, zorder=zorder, label=label)

        # Mark first epoch above threshold
        for ep, d in enumerate(dice):
            if d >= threshold:
                ax.scatter(ep, d, color=MODEL_COLORS[i % len(MODEL_COLORS)],
                           s=100, zorder=4, marker="*")
                break

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Dice Score", fontsize=12)
    ax.set_title(f"Training Race — Label Fraction {label_fraction:.0%}", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── 2. Adaptive LR Dynamics ───────────────────────────────────────────────────

def plot_lr_dynamics(
    history: dict,
    warmup_epochs: int = 10,
    label_fraction: float = 1.0,
    save_path: Optional[str] = None,
):
    """Shows how learning rates evolved: worse model → higher LR."""
    fig, ax = plt.subplots(figsize=(11, 4))

    n_epochs = len(next(iter(history.values()))["lr"])
    ax.axvspan(0, min(warmup_epochs, n_epochs), color=PHASE_BG, zorder=0, label="Warmup")

    for i, (idx, h) in enumerate(history.items()):
        ax.plot(h["lr"], color=MODEL_COLORS[i % len(MODEL_COLORS)],
                linewidth=1.8, label=f"Model {i}")

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Learning Rate", fontsize=12)
    ax.set_title(f"Adaptive LR — Label Fraction {label_fraction:.0%}", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── 3. Model Divergence ───────────────────────────────────────────────────────

def plot_model_divergence(
    history: dict,
    warmup_epochs: int = 10,
    label_fraction: float = 1.0,
    save_path: Optional[str] = None,
):
    """Pairwise Dice spread across models — shows when they converge/diverge."""
    dice_array = np.array([h["dice"] for h in history.values()])  # (n_models, epochs)

    spread = dice_array.max(axis=0) - dice_array.min(axis=0)
    mean_dice = dice_array.mean(axis=0)

    fig, ax = plt.subplots(figsize=(11, 4))
    epochs = list(range(dice_array.shape[1]))
    ax.axvspan(0, min(warmup_epochs, len(epochs)), color=PHASE_BG, zorder=0, label="Warmup")

    ax.fill_between(epochs,
                    mean_dice - spread / 2,
                    mean_dice + spread / 2,
                    alpha=0.25, color=WINNER_COLOR, label="Dice spread (max−min)")
    ax.plot(epochs, mean_dice, color=WINNER_COLOR, linewidth=2.2, label="Mean Dice")
    ax.plot(epochs, spread, color="#E63946", linewidth=1.4, linestyle=":", label="Spread")

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Dice", fontsize=12)
    ax.set_title(f"Model Divergence — Label Fraction {label_fraction:.0%}", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── 4. Label Fraction Comparison (main comparison plot) ───────────────────────

def plot_label_fraction_comparison(
    fractions: list[float],
    parallel_dice: list[float],
    baseline_dice: list[float],
    parallel_epochs: Optional[list[int]] = None,
    baseline_epochs: Optional[list[int]] = None,
    restart_dice: Optional[list[float]] = None,
    restart_epochs: Optional[list[int]] = None,
    save_path: Optional[str] = None,
):
    """
    Two-panel figure:
    - Left:  final Dice vs label fraction (parallel, baseline, and optionally restart)
    - Right: epochs to convergence for each system (when epoch lists are provided)
    """
    has_restart = restart_dice is not None
    has_epochs  = parallel_epochs is not None and baseline_epochs is not None
    n_panels = 2 if has_epochs else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(12 if has_epochs else 7, 5))
    if n_panels == 1:
        axes = [axes]

    x = np.arange(len(fractions))
    pct_labels = [f"{f:.0%}" for f in fractions]
    w = 0.25 if has_restart else 0.35

    # Panel 1: Dice comparison
    ax = axes[0]
    offsets = [-w, 0, w] if has_restart else [-w / 2, w / 2]

    b1 = ax.bar(x + offsets[0], parallel_dice, width=w, color=MODEL_COLORS[0],
                label="Parallel (3 models)", alpha=0.88, edgecolor="white")
    b2 = ax.bar(x + offsets[1], baseline_dice, width=w, color=BASELINE_COLOR,
                label="Baseline (1 model)", alpha=0.88, edgecolor="white")
    bars = list(b1) + list(b2)

    if has_restart:
        b3 = ax.bar(x + offsets[2], restart_dice, width=w, color="#E9C46A",
                    label="Restart (3 models)", alpha=0.88, edgecolor="white")
        bars += list(b3)

    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}",
                ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(pct_labels, fontsize=11)
    ax.set_xlabel("Label Fraction", fontsize=12)
    ax.set_ylabel("Final Dice Score", fontsize=12)
    ax.set_title("Dice Score vs Label Fraction", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: Epochs to convergence
    if has_epochs:
        ax2 = axes[1]
        ax2.bar(x + offsets[0], parallel_epochs, width=w, color=MODEL_COLORS[0],
                label="Parallel", alpha=0.88, edgecolor="white")
        ax2.bar(x + offsets[1], baseline_epochs, width=w, color=BASELINE_COLOR,
                label="Baseline", alpha=0.88, edgecolor="white")
        if has_restart and restart_epochs is not None:
            ax2.bar(x + offsets[2], restart_epochs, width=w, color="#E9C46A",
                    label="Restart", alpha=0.88, edgecolor="white")
        ax2.set_xticks(x)
        ax2.set_xticklabels(pct_labels, fontsize=11)
        ax2.set_xlabel("Label Fraction", fontsize=12)
        ax2.set_ylabel("Epochs to Convergence", fontsize=12)
        ax2.set_title("Convergence Speed", fontsize=13, fontweight="bold")
        ax2.legend(fontsize=10)
        ax2.grid(axis="y", alpha=0.3)

    title = "Parallel / Restart / Baseline Comparison" if has_restart else "Parallel Search vs Single-Model Baseline"
    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── 5. Prediction Gallery ─────────────────────────────────────────────────────

def plot_prediction_gallery(
    models: list,
    dataset,
    device: torch.device,
    winner_idx: int = 0,
    n_samples: int = 5,
    save_path: Optional[str] = None,
):
    """
    Grid: n_samples rows × (image | mask | M0 | M1 | M2 | winner overlay)
    Winner column shows probability heatmap overlaid on the image.
    """
    indices = np.random.choice(len(dataset), min(n_samples, len(dataset)), replace=False)
    n_models = len(models)
    n_cols = 3 + n_models  # image, GT, models..., winner overlay

    _mean = np.array([0.485, 0.456, 0.406])
    _std = np.array([0.229, 0.224, 0.225])

    def denorm(t):
        img = t.cpu().numpy().transpose(1, 2, 0)
        return np.clip(img * _std + _mean, 0, 1)

    fig = plt.figure(figsize=(3.2 * n_cols, 3.2 * n_samples))
    col_titles = ["Image", "Ground Truth"] + [f"Model {i}" for i in range(n_models)] + ["Winner overlay"]

    for row, idx in enumerate(indices):
        image, mask = dataset[idx]
        image_t = image.unsqueeze(0).to(device)

        preds = []
        for m in models:
            m.eval()
            with torch.no_grad():
                prob = torch.sigmoid(m(image_t)).squeeze().cpu().numpy()
            preds.append(prob)

        img_np = denorm(image)
        mask_np = mask.squeeze().numpy()
        winner_prob = preds[winner_idx]

        for col in range(n_cols):
            ax = fig.add_subplot(n_samples, n_cols, row * n_cols + col + 1)
            ax.axis("off")

            if row == 0:
                ax.set_title(col_titles[col], fontsize=10, fontweight="bold", pad=4)

            if col == 0:
                ax.imshow(img_np)
            elif col == 1:
                ax.imshow(mask_np, cmap="Greens", vmin=0, vmax=1)
            elif col < 2 + n_models:
                mi = col - 2
                binary = (preds[mi] > 0.5).astype(float)
                ax.imshow(binary, cmap="Reds", vmin=0, vmax=1)
                # Dice on this sample
                inter = (binary * mask_np).sum()
                union = binary.sum() + mask_np.sum()
                d = (2 * inter + 1e-7) / (union + 1e-7)
                ax.set_xlabel(f"Dice={d:.2f}", fontsize=8)
            else:
                # Winner: image + probability heatmap overlay
                ax.imshow(img_np)
                ax.imshow(winner_prob, cmap="hot", alpha=0.45, vmin=0, vmax=1)

    fig.suptitle("Prediction Gallery", fontsize=16, fontweight="bold")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── 6. Multi-fraction race overview ───────────────────────────────────────────

def plot_all_races(
    all_histories: dict[float, dict],
    warmup_epochs: int = 10,
    threshold: float = 0.75,
    all_winners: Optional[dict[float, int]] = None,
    save_path: Optional[str] = None,
):
    """One row per label fraction — compact race overview across all experiments."""
    fractions = list(all_histories.keys())
    n = len(fractions)

    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, frac in zip(axes, fractions):
        history = all_histories[frac]
        winner_idx = (all_winners or {}).get(frac)
        n_epochs = len(next(iter(history.values()))["dice"])
        ax.axvspan(0, min(warmup_epochs, n_epochs), color=PHASE_BG, zorder=0)
        ax.axhline(threshold, color="#999", linestyle="--", linewidth=1)

        for i, (idx, h) in enumerate(history.items()):
            lw = 2.5 if idx == winner_idx else 1.3
            ax.plot(h["dice"], color=MODEL_COLORS[i % len(MODEL_COLORS)],
                    linewidth=lw, alpha=0.9, label=f"M{i}")

        ax.set_title(f"{frac:.0%} labels", fontsize=11, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Epoch", fontsize=9)
        if ax is axes[0]:
            ax.set_ylabel("Dice", fontsize=10)
        ax.grid(axis="y", alpha=0.25)

    handles = [Line2D([0], [0], color=c, linewidth=2, label=f"M{i}")
               for i, c in enumerate(MODEL_COLORS)]
    fig.legend(handles=handles, loc="upper right", fontsize=9)
    fig.suptitle("Training Race — All Label Fractions", fontsize=14, fontweight="bold")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
