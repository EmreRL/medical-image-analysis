import os
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF


class KvasirDataset(Dataset):
    def __init__(
        self,
        image_paths: List[str],
        mask_paths: List[str],
        image_size: int = 256,
        augment: bool = False,
    ):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.image_size = image_size
        self.augment = augment

        self.normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx]).convert("L")

        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)

        if self.augment:
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() > 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)
            if random.random() > 0.5:
                angle = random.choice([90, 180, 270])
                image = TF.rotate(image, angle)
                mask = TF.rotate(mask, angle)

        image = TF.to_tensor(image)
        image = self.normalize(image)
        mask = TF.to_tensor(mask)
        mask = (mask > 0.5).float()

        return image, mask


def load_kvasir_paths(data_root: str) -> Tuple[List[str], List[str]]:
    root = Path(data_root)
    img_dir = root / "images"
    mask_dir = root / "masks"

    stems = sorted(p.stem for p in img_dir.glob("*.jpg"))
    image_paths = [str(img_dir / f"{s}.jpg") for s in stems]
    mask_paths = [str(mask_dir / f"{s}.jpg") for s in stems]

    missing = [p for p in image_paths + mask_paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Missing files: {missing[:5]}")

    return image_paths, mask_paths


def make_splits(
    image_paths: List[str],
    mask_paths: List[str],
    label_fraction: float = 1.0,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[List, List, List, List]:
    random.seed(seed)
    n = len(image_paths)
    indices = list(range(n))
    random.shuffle(indices)

    n_val = max(1, int(n * val_fraction))
    val_idx = indices[:n_val]
    train_pool = indices[n_val:]

    n_labeled = max(1, int(len(train_pool) * label_fraction))
    train_idx = train_pool[:n_labeled]

    train_imgs = [image_paths[i] for i in train_idx]
    train_masks = [mask_paths[i] for i in train_idx]
    val_imgs = [image_paths[i] for i in val_idx]
    val_masks = [mask_paths[i] for i in val_idx]

    return train_imgs, train_masks, val_imgs, val_masks


def make_loaders(
    train_imgs, train_masks, val_imgs, val_masks,
    batch_size: int = 8,
    image_size: int = 256,
    num_workers: int = 2,
):
    train_ds = KvasirDataset(train_imgs, train_masks, image_size=image_size, augment=True)
    val_ds = KvasirDataset(val_imgs, val_masks, image_size=image_size, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader
