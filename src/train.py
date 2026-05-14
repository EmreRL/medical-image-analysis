import csv
import copy
import os
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluate import evaluate, evaluate_all


# ── Losses ────────────────────────────────────────────────────────────────────

def _dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    pred = torch.sigmoid(pred)
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1 - (2 * inter + eps) / (union + eps)).mean()


def _seg_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(pred, target)
    return 0.5 * bce + 0.5 * _dice_loss(pred, target)


# ── Weight blending ────────────────────────────────────────────────────────────

def blend_weights(dst: nn.Module, src: nn.Module, alpha: float = 0.1) -> None:
    """dst ← (1−α)·dst + α·src  (in-place, no grad)"""
    with torch.no_grad():
        for p_dst, p_src in zip(dst.parameters(), src.parameters()):
            p_dst.data.lerp_(p_src.data, alpha)


# ── Restart helpers ───────────────────────────────────────────────────────────

def _is_stagnating(dice_history: list, window: int, eps: float) -> bool:
    """True if net Dice improvement over the last `window` epochs is below eps."""
    if len(dice_history) <= window:
        return False
    return dice_history[-1] - dice_history[-(window + 1)] < eps


def hard_restart(
    dst: nn.Module,
    src: nn.Module,
    sigma: float,
    base_lr: float,
) -> torch.optim.Adam:
    """Copy src weights into dst + Gaussian noise. Returns a fresh Adam optimizer."""
    with torch.no_grad():
        for p_dst, p_src in zip(dst.parameters(), src.parameters()):
            p_dst.data.copy_(p_src.data + torch.randn_like(p_src.data) * sigma)
    return torch.optim.Adam(dst.parameters(), lr=base_lr, weight_decay=1e-5)


class RestartEventLogger:
    HEADER = ["epoch", "model_id", "source_elite_id", "pre_dice", "sigma_used", "label_fraction"]

    def __init__(self, path: str):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(self.HEADER)

    def log(self, rows: list[dict]) -> None:
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.HEADER).writerows(rows)


# ── Adaptive LR ───────────────────────────────────────────────────────────────

def adaptive_lr(base_lr: float, dice: float, beta: float = 1.0) -> float:
    """Worse model gets a higher learning rate (up to base_lr*(1+beta))."""
    return base_lr * (1.0 + beta * (1.0 - min(dice, 1.0)))


# ── CSV logger ────────────────────────────────────────────────────────────────

class MetricsLogger:
    HEADER = ["epoch", "model_id", "dice", "iou", "lr", "phase", "label_fraction", "is_best"]

    def __init__(self, path: str):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(self.HEADER)

    def log(self, rows: list[dict]):
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.HEADER)
            w.writerows(rows)


# ── Main training function ────────────────────────────────────────────────────

def parallel_train(
    models: list[nn.Module],
    train_loader,
    val_loader,
    device: torch.device,
    *,
    base_lr: float = 1e-4,
    warmup_epochs: int = 10,
    max_epochs: int = 150,
    blend_alpha: float = 0.10,
    beta: float = 1.0,
    threshold: float = 0.75,
    patience: int = 5,
    label_fraction: float = 1.0,
    metrics_path: str = "results/metrics.csv",
    checkpoint_dir: str = "results/checkpoints",
    verbose: bool = True,
) -> tuple[int, dict]:
    """
    Train N models in parallel with adaptive LR and weight blending.

    Returns
    -------
    winner_idx : int
    history    : dict  {model_id: {"dice": [...], "iou": [...], "lr": [...]}}
    """
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    logger = MetricsLogger(metrics_path)

    n = len(models)
    for m in models:
        m.to(device)

    optimizers = [torch.optim.Adam(m.parameters(), lr=base_lr, weight_decay=1e-5) for m in models]

    history = {i: {"dice": [], "iou": [], "lr": []} for i in range(n)}
    recent_dice = [deque(maxlen=patience) for _ in range(n)]
    winner_idx: Optional[int] = None

    for epoch in range(max_epochs):
        phase = "warmup" if epoch < warmup_epochs else "competition"

        # ── Train step ─────────────────────────────────────────────────────
        for m in models:
            m.train()

        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            for model, opt in zip(models, optimizers):
                opt.zero_grad()
                loss = _seg_loss(model(images), masks)
                loss.backward()
                opt.step()

        # ── Evaluate ───────────────────────────────────────────────────────
        results = evaluate_all(models, val_loader, device)
        dice_scores = [r["dice"] for r in results]
        iou_scores = [r["iou"] for r in results]
        best_idx = int(np.argmax(dice_scores))

        # ── Adaptive LR ────────────────────────────────────────────────────
        current_lrs = []
        for i, (opt, d) in enumerate(zip(optimizers, dice_scores)):
            lr = adaptive_lr(base_lr, d, beta)
            for pg in opt.param_groups:
                pg["lr"] = lr
            current_lrs.append(lr)

        # ── Weight blending (competition phase only) ───────────────────────
        if phase == "competition":
            for j in range(n):
                if j != best_idx:
                    blend_weights(models[j], models[best_idx], alpha=blend_alpha)

        # ── Track history ──────────────────────────────────────────────────
        rows = []
        for i in range(n):
            history[i]["dice"].append(dice_scores[i])
            history[i]["iou"].append(iou_scores[i])
            history[i]["lr"].append(current_lrs[i])
            recent_dice[i].append(dice_scores[i])
            rows.append({
                "epoch": epoch,
                "model_id": i,
                "dice": round(dice_scores[i], 5),
                "iou": round(iou_scores[i], 5),
                "lr": round(current_lrs[i], 7),
                "phase": phase,
                "label_fraction": label_fraction,
                "is_best": int(i == best_idx),
            })
        logger.log(rows)

        if verbose:
            dice_str = "  ".join(f"M{i}={d:.3f}" for i, d in enumerate(dice_scores))
            print(f"[{epoch+1:3d}/{max_epochs}] {phase:11s} | {dice_str} | best=M{best_idx}")

        # ── Threshold check ────────────────────────────────────────────────
        if len(recent_dice[best_idx]) == patience:
            avg = np.mean(list(recent_dice[best_idx]))
            if avg >= threshold:
                if verbose:
                    print(f"\n★  M{best_idx} crossed threshold  ({avg:.3f} ≥ {threshold})  — stopping.")
                winner_idx = best_idx
                break

    if winner_idx is None:
        winner_idx = int(np.argmax([h["dice"][-1] for h in history.values()]))
        if verbose:
            print(f"\nMax epochs reached. Winner by final Dice: M{winner_idx}")

    ckpt = Path(checkpoint_dir) / f"winner_frac{label_fraction:.2f}.pth"
    torch.save(models[winner_idx].state_dict(), ckpt)
    if verbose:
        print(f"Saved winner checkpoint → {ckpt}")

    return winner_idx, history


# ── Baseline: single-model training ──────────────────────────────────────────

def single_train(
    model: nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    *,
    base_lr: float = 1e-4,
    max_epochs: int = 150,
    threshold: float = 0.75,
    patience: int = 5,
    label_fraction: float = 1.0,
    metrics_path: str = "results/metrics_baseline.csv",
    checkpoint_dir: str = "results/checkpoints",
    verbose: bool = True,
) -> dict:
    """Standard single-model training for baseline comparison."""
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    logger = MetricsLogger(metrics_path)

    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=base_lr, weight_decay=1e-5)
    history = {"dice": [], "iou": []}
    recent = deque(maxlen=patience)

    for epoch in range(max_epochs):
        model.train()
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            opt.zero_grad()
            _seg_loss(model(images), masks).backward()
            opt.step()

        res = evaluate(model, val_loader, device)
        history["dice"].append(res["dice"])
        history["iou"].append(res["iou"])
        recent.append(res["dice"])

        logger.log([{
            "epoch": epoch,
            "model_id": 0,
            "dice": round(res["dice"], 5),
            "iou": round(res["iou"], 5),
            "lr": base_lr,
            "phase": "training",
            "label_fraction": label_fraction,
            "is_best": 1,
        }])

        if verbose:
            print(f"[{epoch+1:3d}/{max_epochs}] baseline | dice={res['dice']:.3f}")

        if len(recent) == patience and np.mean(recent) >= threshold:
            if verbose:
                print(f"\n★  Baseline crossed threshold at epoch {epoch+1}")
            break

    ckpt = Path(checkpoint_dir) / f"baseline_frac{label_fraction:.2f}.pth"
    torch.save(model.state_dict(), ckpt)
    return history


# ── Restart-based population search ──────────────────────────────────────────

def restart_train(
    models: list[nn.Module],
    train_loader,
    val_loader,
    device: torch.device,
    *,
    base_lr: float = 1e-4,
    warmup_epochs: int = 10,
    max_epochs: int = 150,
    beta: float = 1.0,
    threshold: float = 0.75,
    patience: int = 5,
    stagnation_window: int = 7,
    stagnation_eps: float = 0.005,
    sigma_base: float = 1e-3,
    restart_cooldown: int = 10,
    label_fraction: float = 1.0,
    metrics_path: str = "results/metrics_restart.csv",
    checkpoint_dir: str = "results/checkpoints",
    restart_events_path: str = "results/restart_events.csv",
    verbose: bool = True,
) -> tuple[int, dict]:
    """
    Train N models in parallel with adaptive LR and quality-gated hard restarts.

    A non-best model triggers a restart when its net Dice improvement over the
    last `stagnation_window` epochs falls below `stagnation_eps`. On restart its
    weights are replaced with the best model's weights + Gaussian noise; its
    optimizer is reset. The best model is never modified.

    Returns
    -------
    winner_idx : int
    history    : dict  {model_id: {"dice": [...], "iou": [...], "lr": [...]}}
    """
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    logger       = MetricsLogger(metrics_path)
    event_logger = RestartEventLogger(restart_events_path)

    n = len(models)
    for m in models:
        m.to(device)

    optimizers  = [torch.optim.Adam(m.parameters(), lr=base_lr, weight_decay=1e-5) for m in models]
    history     = {i: {"dice": [], "iou": [], "lr": []} for i in range(n)}
    recent_dice = [deque(maxlen=patience) for _ in range(n)]
    cooldowns   = [0] * n
    winner_idx: Optional[int] = None

    for epoch in range(max_epochs):
        phase = "warmup" if epoch < warmup_epochs else "competition"

        # ── Train step ─────────────────────────────────────────────────────
        for m in models:
            m.train()
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            for model, opt in zip(models, optimizers):
                opt.zero_grad()
                _seg_loss(model(images), masks).backward()
                opt.step()

        # ── Evaluate ───────────────────────────────────────────────────────
        results     = evaluate_all(models, val_loader, device)
        dice_scores = [r["dice"] for r in results]
        iou_scores  = [r["iou"]  for r in results]
        best_idx    = int(np.argmax(dice_scores))

        # ── Adaptive LR ────────────────────────────────────────────────────
        current_lrs = []
        for i, (opt, d) in enumerate(zip(optimizers, dice_scores)):
            lr = adaptive_lr(base_lr, d, beta)
            for pg in opt.param_groups:
                pg["lr"] = lr
            current_lrs.append(lr)

        # ── Track history ──────────────────────────────────────────────────
        rows = []
        for i in range(n):
            history[i]["dice"].append(dice_scores[i])
            history[i]["iou"].append(iou_scores[i])
            history[i]["lr"].append(current_lrs[i])
            recent_dice[i].append(dice_scores[i])
            rows.append({
                "epoch":          epoch,
                "model_id":       i,
                "dice":           round(dice_scores[i], 5),
                "iou":            round(iou_scores[i],  5),
                "lr":             round(current_lrs[i], 7),
                "phase":          phase,
                "label_fraction": label_fraction,
                "is_best":        int(i == best_idx),
            })
        logger.log(rows)

        if verbose:
            dice_str = "  ".join(f"M{i}={d:.3f}" for i, d in enumerate(dice_scores))
            print(f"[{epoch+1:3d}/{max_epochs}] {phase:11s} | {dice_str} | best=M{best_idx}")

        # ── Restart logic (competition phase only) ─────────────────────────
        if phase == "competition":
            # decrement first → model is shielded for restart_cooldown epochs after the restart epoch
            cooldowns = [max(0, c - 1) for c in cooldowns]
            for j in range(n):
                if j == best_idx or cooldowns[j] > 0:
                    continue
                if _is_stagnating(history[j]["dice"], stagnation_window, stagnation_eps):
                    sigma = sigma_base * (1.0 + dice_scores[best_idx] - dice_scores[j])
                    optimizers[j] = hard_restart(models[j], models[best_idx], sigma, current_lrs[j])
                    cooldowns[j]  = restart_cooldown
                    recent_dice[j].clear()
                    event_logger.log([{
                        "epoch":           epoch,
                        "model_id":        j,
                        "source_elite_id": best_idx,
                        "pre_dice":        round(dice_scores[j], 5),
                        "sigma_used":      round(sigma, 6),
                        "label_fraction":  label_fraction,
                    }])
                    if verbose:
                        print(f"  ↩ M{j} restarted from M{best_idx}  "
                              f"(pre_dice={dice_scores[j]:.3f}, σ={sigma:.2e})")

        # ── Threshold check ────────────────────────────────────────────────
        if len(recent_dice[best_idx]) == patience:
            avg = np.mean(list(recent_dice[best_idx]))
            if avg >= threshold:
                if verbose:
                    print(f"\n★  M{best_idx} crossed threshold ({avg:.3f} ≥ {threshold}) — stopping.")
                winner_idx = best_idx
                break

    if winner_idx is None:
        winner_idx = int(np.argmax([h["dice"][-1] for h in history.values()]))
        if verbose:
            print(f"\nMax epochs reached. Winner by final Dice: M{winner_idx}")

    ckpt = Path(checkpoint_dir) / f"restart_frac{label_fraction:.2f}.pth"
    torch.save(models[winner_idx].state_dict(), ckpt)
    if verbose:
        print(f"Saved winner checkpoint → {ckpt}")

    return winner_idx, history
