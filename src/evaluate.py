import torch
import numpy as np


def dice_score(pred_logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, eps: float = 1e-7) -> float:
    pred = (torch.sigmoid(pred_logits) > threshold).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return ((2 * intersection + eps) / (union + eps)).mean().item()


def iou_score(pred_logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, eps: float = 1e-7) -> float:
    pred = (torch.sigmoid(pred_logits) > threshold).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - intersection
    return ((intersection + eps) / (union + eps)).mean().item()


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader, device: torch.device) -> dict:
    model.eval()
    dice_vals, iou_vals = [], []

    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        outputs = model(images)
        dice_vals.append(dice_score(outputs, masks))
        iou_vals.append(iou_score(outputs, masks))

    return {
        "dice": float(np.mean(dice_vals)),
        "iou": float(np.mean(iou_vals)),
    }


@torch.no_grad()
def evaluate_all(models: list, loader, device: torch.device) -> list[dict]:
    return [evaluate(m, loader, device) for m in models]
