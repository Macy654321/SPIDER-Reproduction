"""
Semantic U-Net training for SPIDER using all slices above a foreground-ratio threshold.

Compared with the fixed-depth version, this version:
1. Traverses every slice in each 3D MRI volume.
2. Keeps slices whose foreground_ratio >= --min_foreground_ratio.
3. Applies the same threshold to both training and validation sets.
4. Keeps the 4-class semantic mapping:
   0 background, 1 vertebrae, 2 spinal canal, 3 intervertebral discs.

Example:
python unet_spider_semantic_threshold_slices_balanced.py ^
  --train ^
  --min_foreground_ratio 0.1 ^
  --epochs 80 ^
  --batch_size 4 ^
  --class_weights "0.05,1.5,15.0,8.0" ^
  --dice_weight 1.0
"""



import os
import argparse
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset as TorchDataset
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from datasets import load_dataset, load_from_disk, DownloadConfig


NUM_CLASSES = 4

CLASS_NAMES = {
    0: "background",
    1: "vertebrae",
    2: "spinal canal",
    3: "intervertebral discs",
}


def raw_mask_to_semantic(mask_np: np.ndarray) -> np.ndarray:
    """Convert SPIDER raw instance labels to 4 semantic labels."""
    semantic = np.zeros_like(mask_np, dtype=np.int64)
    semantic[(mask_np >= 1) & (mask_np <= 9)] = 1
    semantic[mask_np == 100] = 2
    semantic[(mask_np >= 201) & (mask_np <= 209)] = 3
    return semantic

class EncodeBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, maxpool_first=False):
        if maxpool_first:
            x = F.max_pool2d(x, kernel_size=2, stride=2)
        return self.encode(x)


class DecodeBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            in_channels,
            in_channels // 2,
            kernel_size=2,
            stride=2,
        )
        self.decode = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = self.upsample(x)

        height_diff = skip.size(2) - x.size(2)
        width_diff = skip.size(3) - x.size(3)
        pad = [
            width_diff // 2,
            width_diff - width_diff // 2,
            height_diff // 2,
            height_diff - height_diff // 2,
        ]

        x = F.pad(x, pad)
        x = torch.cat([x, skip], dim=1)
        return self.decode(x)


class SimpleUNet(nn.Module):
    def __init__(self, in_channels=1, n_classes=4):
        super().__init__()

        self.encode_1 = EncodeBlock(in_channels, 64)
        self.encode_2 = EncodeBlock(64, 128)
        self.encode_3 = EncodeBlock(128, 256)
        self.encode_4 = EncodeBlock(256, 512)

        self.encode_last = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(512, 1024, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(1024, 1024, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.decode_1 = DecodeBlock(1024, 512)
        self.decode_2 = DecodeBlock(512, 256)
        self.decode_3 = DecodeBlock(256, 128)
        self.decode_4 = DecodeBlock(128, 64)

        self.decode_last = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.encode_1(x)
        x2 = self.encode_2(x1, maxpool_first=True)
        x3 = self.encode_3(x2, maxpool_first=True)
        x4 = self.encode_4(x3, maxpool_first=True)

        x = self.encode_last(x4)

        x = self.decode_1(x, skip=x4)
        x = self.decode_2(x, skip=x3)
        x = self.decode_3(x, skip=x2)
        x = self.decode_4(x, skip=x1)

        return self.decode_last(x)


def load_spider_dataset(args):
    if args.local_dataset_dir and os.path.exists(args.local_dataset_dir):
        print(f"Loading dataset from local disk: {args.local_dataset_dir}")
        return load_from_disk(args.local_dataset_dir)

    print("Loading dataset from HuggingFace...")
    download_config = DownloadConfig(
        resume_download=True,
        max_retries=args.max_retries,
        storage_options={"timeout": args.timeout},
    )

    dataset = load_dataset(
        "cdoswald/SPIDER",
        name=args.dataset_name,
        trust_remote_code=True,
        cache_dir=args.cache_dir,
        download_config=download_config,
    )

    if args.save_dataset_dir:
        print(f"Saving dataset to: {args.save_dataset_dir}")
        dataset.save_to_disk(args.save_dataset_dir)

    return dataset


def normalize_image(image_np):
    image_np = image_np.astype(np.float32)
    min_v = float(image_np.min())
    max_v = float(image_np.max())

    if max_v > min_v:
        image_np = (image_np - min_v) / (max_v - min_v)
    else:
        image_np = np.zeros_like(image_np, dtype=np.float32)

    return image_np


def get_fixed_slice(example, depth_idx, device=None):
    n_slices = len(example["image"])
    d = depth_idx if depth_idx < n_slices else n_slices // 2

    image_np = np.array(example["image"][d], dtype=np.float32).squeeze()
    raw_mask_np = np.array(example["mask"][d], dtype=np.int64).squeeze()

    image_np = normalize_image(image_np)
    semantic_mask_np = raw_mask_to_semantic(raw_mask_np)

    image = torch.tensor(image_np, dtype=torch.float32)[None, :, :]
    mask = torch.tensor(semantic_mask_np, dtype=torch.long)

    if device is not None:
        image = image.to(device)
        mask = mask.to(device)

    return image, mask


class SpiderSemanticThresholdSliceDataset(TorchDataset):
    """
    Slice-level dataset.

    This dataset does NOT use a fixed depth index for training.
    Instead, it traverses every slice in every 3D MRI volume and keeps the
    slices whose foreground ratio is greater than or equal to min_foreground_ratio.

    Each item in self.indices is:
        (sample_idx, depth_idx)

    min_foreground_ratio:
        foreground pixels / all pixels.
        For example, 0.1 means the annotated foreground area must cover at least
        10% of the whole slice.
    """

    def __init__(self, hf_split, min_foreground_ratio=0.0):
        self.hf_split = hf_split
        self.min_foreground_ratio = min_foreground_ratio
        self.indices = []

        total_slices = 0

        for sample_idx in range(len(hf_split)):
            sample = hf_split[sample_idx]
            n_slices = len(sample["mask"])

            for depth_idx in range(n_slices):
                raw_mask_np = np.array(
                    sample["mask"][depth_idx],
                    dtype=np.int64
                ).squeeze()

                semantic_mask_np = raw_mask_to_semantic(raw_mask_np)
                foreground_ratio = float(np.mean(semantic_mask_np > 0))

                total_slices += 1

                if foreground_ratio >= min_foreground_ratio:
                    self.indices.append((sample_idx, depth_idx))

        print(
            f"Threshold-slice dataset built | "
            f"min_foreground_ratio={min_foreground_ratio} | "
            f"kept_slices={len(self.indices)}/{total_slices} | "
            f"volumes={len(hf_split)}"
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        sample_idx, depth_idx = self.indices[idx]

        return get_fixed_slice(
            example=self.hf_split[sample_idx],
            depth_idx=depth_idx,
            device=None,
        )


def dice_loss(logits, target, num_classes=4, ignore_background=True, eps=1e-6):
    """
    Multi-class soft Dice loss.

    logits: [B, C, H, W]
    target: [B, H, W]
    """
    probs = torch.softmax(logits, dim=1)

    target_one_hot = F.one_hot(target, num_classes=num_classes)
    target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()

    if ignore_background:
        probs = probs[:, 1:, :, :]
        target_one_hot = target_one_hot[:, 1:, :, :]

    dims = (0, 2, 3)
    intersection = torch.sum(probs * target_one_hot, dims)
    denominator = torch.sum(probs, dims) + torch.sum(target_one_hot, dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)

    return 1.0 - dice.mean()


def parse_class_weights(s: str) -> List[float]:
    values = [float(x.strip()) for x in s.split(",")]
    if len(values) != NUM_CLASSES:
        raise ValueError(f"--class_weights must contain {NUM_CLASSES} values, got {len(values)}")
    return values


def calculate_class_distribution(dataset, split="train", min_foreground_ratio=0.0):
    """
    Calculate class pixel distribution over all slices in a split.
    Only slices whose foreground ratio >= min_foreground_ratio are counted.
    """
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)

    total_slices = 0
    kept_slices = 0

    for sample in dataset[split]:
        n_slices = len(sample["mask"])

        for depth_idx in range(n_slices):
            raw_mask_np = np.array(sample["mask"][depth_idx], dtype=np.int64).squeeze()
            semantic_mask_np = raw_mask_to_semantic(raw_mask_np)

            foreground_ratio = float(np.mean(semantic_mask_np > 0))
            total_slices += 1

            if foreground_ratio < min_foreground_ratio:
                continue

            kept_slices += 1

            counts += np.bincount(
                semantic_mask_np.reshape(-1),
                minlength=NUM_CLASSES,
            )

    total_pixels = counts.sum()

    print(
        f"\nClass pixel distribution on split='{split}' | "
        f"min_foreground_ratio={min_foreground_ratio} | "
        f"kept_slices={kept_slices}/{total_slices}:"
    )

    for c in range(NUM_CLASSES):
        ratio = counts[c] / total_pixels if total_pixels > 0 else 0.0
        print(f"  {c} {CLASS_NAMES[c]:<24} pixels={counts[c]:>12} ratio={ratio:.6f}")

    return counts


def make_loss_functions(device, class_weights, dice_weight):
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    ce_criterion = nn.CrossEntropyLoss(weight=weight_tensor)

    def combined_loss(logits, target):
        ce = ce_criterion(logits, target)
        dl = dice_loss(
            logits=logits,
            target=target,
            num_classes=NUM_CLASSES,
            ignore_background=True,
        )
        loss = ce + dice_weight * dl
        return loss, ce.detach(), dl.detach()

    return combined_loss


def batch_mean_dice(logits, target, num_classes=4, ignore_background=True, eps=1e-6):
    with torch.no_grad():
        pred = torch.argmax(logits, dim=1)
        dice_values = []
        start_cls = 1 if ignore_background else 0

        for c in range(start_cls, num_classes):
            pred_c = (pred == c).float()
            target_c = (target == c).float()

            inter = torch.sum(pred_c * target_c)
            denom = torch.sum(pred_c) + torch.sum(target_c)

            if denom.item() > 0:
                dice = (2.0 * inter + eps) / (denom + eps)
                dice_values.append(dice.item())

        if not dice_values:
            return 0.0

        return float(np.mean(dice_values))


def train(
    model,
    dataset,
    device,
    models_dir,
    n_epochs=40,
    depth_idx=4,
    lr=1e-4,
    batch_size=4,
    num_workers=0,
    weight_decay=0.0,
    save_every_epoch=False,
    class_weights=None,
    dice_weight=0.5,
    min_foreground_ratio=0.001,
):
    os.makedirs(models_dir, exist_ok=True)

    train_dataset = SpiderSemanticThresholdSliceDataset(
        dataset["train"],
        min_foreground_ratio=min_foreground_ratio,
    )

    val_dataset = SpiderSemanticThresholdSliceDataset(
        dataset["validation"],
        min_foreground_ratio=min_foreground_ratio,
    )

    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    print("train_dataset:", len(train_dataset))
    print("val_dataset:", len(val_dataset))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        betas=(0.99, 0.999),
        weight_decay=weight_decay,
    )

    if class_weights is None:
        class_weights = [0.1, 2.0, 8.0, 6.0]

    combined_loss = make_loss_functions(
        device=device,
        class_weights=class_weights,
        dice_weight=dice_weight,
    )

    lowest_val_loss = None
    best_model_path = None

    print(
        f"\nTraining config:\n"
        f"  task=semantic segmentation\n"
        f"  classes={CLASS_NAMES}\n"
        f"  epochs={n_epochs}\n"
        f"  batch_size={batch_size}\n"
        f"  lr={lr}\n"
        f"  weight_decay={weight_decay}\n"
        f"  training_slice_selection=all slices with foreground_ratio >= threshold\n"
        f"  visualize_depth_idx={depth_idx}\n"
        f"  num_workers={num_workers}\n"
        f"  num_classes={NUM_CLASSES}\n"
        f"  class_weights={class_weights}\n"
        f"  dice_weight={dice_weight}\n"
        f"  min_foreground_ratio={min_foreground_ratio}\n"
    )

    for epoch in range(n_epochs):
        model.train()

        train_loss_sum = 0.0
        train_ce_sum = 0.0
        train_dice_loss_sum = 0.0
        train_fg_dice_sum = 0.0

        for train_image, train_mask in train_loader:
            train_image = train_image.to(device, non_blocking=True)
            train_mask = train_mask.to(device, non_blocking=True)

            output = model(train_image)

            optimizer.zero_grad(set_to_none=True)
            loss, ce_value, dice_value = combined_loss(output, train_mask)
            loss.backward()
            optimizer.step()

            bs = train_image.size(0)
            train_loss_sum += loss.item() * bs
            train_ce_sum += ce_value.item() * bs
            train_dice_loss_sum += dice_value.item() * bs
            train_fg_dice_sum += batch_mean_dice(output, train_mask, NUM_CLASSES, ignore_background=True) * bs

        train_loss = train_loss_sum / max(len(train_dataset), 1)
        train_ce = train_ce_sum / max(len(train_dataset), 1)
        train_dice_loss = train_dice_loss_sum / max(len(train_dataset), 1)
        train_fg_dice = train_fg_dice_sum / max(len(train_dataset), 1)

        model.eval()

        val_loss_sum = 0.0
        val_ce_sum = 0.0
        val_dice_loss_sum = 0.0
        val_fg_dice_sum = 0.0

        with torch.no_grad():
            for val_image, val_mask in val_loader:
                val_image = val_image.to(device, non_blocking=True)
                val_mask = val_mask.to(device, non_blocking=True)

                output = model(val_image)
                loss, ce_value, dice_value = combined_loss(output, val_mask)

                bs = val_image.size(0)
                val_loss_sum += loss.item() * bs
                val_ce_sum += ce_value.item() * bs
                val_dice_loss_sum += dice_value.item() * bs
                val_fg_dice_sum += batch_mean_dice(output, val_mask, NUM_CLASSES, ignore_background=True) * bs

        val_loss = val_loss_sum / max(len(val_dataset), 1)
        val_ce = val_ce_sum / max(len(val_dataset), 1)
        val_dice_loss = val_dice_loss_sum / max(len(val_dataset), 1)
        val_fg_dice = val_fg_dice_sum / max(len(val_dataset), 1)

        print(
            f"Epoch {epoch + 1}/{n_epochs} | "
            f"train loss: {train_loss:.6f} | "
            f"train ce: {train_ce:.6f} | "
            f"train dice_loss: {train_dice_loss:.6f} | "
            f"train fg_dice: {train_fg_dice:.4f} | "
            f"val loss: {val_loss:.6f} | "
            f"val ce: {val_ce:.6f} | "
            f"val dice_loss: {val_dice_loss:.6f} | "
            f"val fg_dice: {val_fg_dice:.4f}"
        )

        if lowest_val_loss is None or val_loss < lowest_val_loss:
            lowest_val_loss = val_loss
            best_model_path = os.path.join(models_dir, "UNet_SPIDER_semantic_fixed_depth_balanced_best.pt")

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_classes": NUM_CLASSES,
                    "class_names": CLASS_NAMES,
                    "depth_idx": depth_idx,
                    "class_weights": class_weights,
                    "dice_weight": dice_weight,
                    "min_foreground_ratio": min_foreground_ratio,
                    "slice_selection": "all_slices_above_foreground_threshold",
                    "label_rule": "0=background, 1-9=vertebrae, 100=spinal canal, 201-209=intervertebral discs",
                },
                best_model_path,
            )

            print(f"Best model saved: {best_model_path}")

        if save_every_epoch:
            epoch_model_path = os.path.join(
                models_dir,
                f"UNet_SPIDER_semantic_fixed_depth_balanced_epoch{epoch + 1}.pt",
            )

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_classes": NUM_CLASSES,
                    "class_names": CLASS_NAMES,
                    "depth_idx": depth_idx,
                    "class_weights": class_weights,
                    "dice_weight": dice_weight,
                    "min_foreground_ratio": min_foreground_ratio,
                    "slice_selection": "all_slices_above_foreground_threshold",
                    "label_rule": "0=background, 1-9=vertebrae, 100=spinal canal, 201-209=intervertebral discs",
                },
                epoch_model_path,
            )

            print(f"Epoch model saved: {epoch_model_path}")

    return best_model_path


def load_checkpoint(model_path, device):
    ckpt = torch.load(model_path, map_location=device)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        num_classes = int(ckpt.get("num_classes", NUM_CLASSES))
        model = SimpleUNet(in_channels=1, n_classes=num_classes).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model = SimpleUNet(in_channels=1, n_classes=NUM_CLASSES).to(device)
        model.load_state_dict(ckpt)

    model.eval()
    return model


def predict_one(model, sample, depth_idx, device):
    model.eval()
    with torch.no_grad():
        image, mask = get_fixed_slice(sample, depth_idx, device=device)
        image_batch = image[None, :, :, :]
        output = model(image_batch)
        pred = torch.argmax(output, dim=1)
    return pred, image_batch, mask[None, :, :]


def get_semantic_cmap():
    return ListedColormap(["black", "tab:blue", "tab:green", "tab:red"])


def visualize_raw_mask(dataset, split="train", sample_idx=0, depth_idx=4):
    sample = dataset[split][sample_idx]
    n_slices = len(sample["image"])
    d = depth_idx if depth_idx < n_slices else n_slices // 2

    image_np = np.array(sample["image"][d], dtype=np.float32).squeeze()
    raw_mask_np = np.array(sample["mask"][d], dtype=np.int64).squeeze()
    semantic_mask_np = raw_mask_to_semantic(raw_mask_np)
    image_np = normalize_image(image_np)

    print(f"Unique raw labels in {split}[{sample_idx}], depth_idx={d}: {np.unique(raw_mask_np)}")
    print(f"Unique semantic labels: {np.unique(semantic_mask_np)}")
    print(f"Semantic classes: {CLASS_NAMES}")

    cmap = get_semantic_cmap()
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(image_np, cmap="gray", origin="lower")
    plt.title("Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(raw_mask_np, cmap="tab20", origin="lower")
    plt.title("Raw instance mask")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(image_np, cmap="gray", origin="lower")
    plt.imshow(semantic_mask_np, cmap=cmap, vmin=0, vmax=NUM_CLASSES - 1, origin="lower", alpha=0.65)
    plt.title("Semantic mask\n0 bg, 1 vertebrae, 2 canal, 3 IVD")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def visualize_predictions(model, dataset, device, depth_idx=4, start_idx=0, end_idx=3):
    cmap = get_semantic_cmap()
    test_split = dataset["test"]

    for i in range(start_idx, min(end_idx, len(test_split))):
        sample = test_split[i]
        prediction, test_image, test_mask = predict_one(model, sample, depth_idx, device)

        image_2d = test_image.cpu().squeeze().numpy()
        mask_2d = test_mask.cpu().squeeze().numpy()
        pred_2d = prediction.cpu().squeeze().numpy()
        error_2d = (mask_2d != pred_2d).astype(np.int64)

        fig, ax = plt.subplots(1, 4, figsize=(18, 8))

        ax[0].imshow(image_2d, cmap="gray", origin="lower")
        ax[0].set_title(f"Test Image | idx={i}, depth_idx={depth_idx}")

        ax[1].imshow(image_2d, cmap="gray", origin="lower")
        ax[1].imshow(mask_2d, cmap=cmap, vmin=0, vmax=NUM_CLASSES - 1, origin="lower", alpha=0.65)
        ax[1].set_title("Ground Truth Semantic Mask")

        ax[2].imshow(image_2d, cmap="gray", origin="lower")
        ax[2].imshow(pred_2d, cmap=cmap, vmin=0, vmax=NUM_CLASSES - 1, origin="lower", alpha=0.65)
        ax[2].set_title("Predicted Semantic Mask")

        ax[3].imshow(image_2d, cmap="gray", origin="lower")
        ax[3].imshow(error_2d, cmap=ListedColormap(["black", "yellow"]), vmin=0, vmax=1, origin="lower", alpha=0.65)
        ax[3].set_title("Error Map")

        for a in ax:
            a.axis("off")

        plt.suptitle("0=background, 1=vertebrae, 2=spinal canal, 3=intervertebral discs")
        plt.tight_layout()
        plt.show()


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--local_dataset_dir",
        type=str,
        default=r"E:\pycharmProject\SPIDER\dataset",
        help="Path saved by dataset.save_to_disk(...).",
    )
    parser.add_argument("--save_dataset_dir", type=str, default="")
    parser.add_argument("--dataset_name", type=str, default="default", choices=["demo", "default"])
    parser.add_argument("--cache_dir", type=str, default=r"E:\pycharmProject\huggingface_cache")
    parser.add_argument("--timeout", type=int, default=36000)
    parser.add_argument("--max_retries", type=int, default=50)

    parser.add_argument("--models_dir", type=str, default=r"E:\pycharmProject\SPIDER\Models")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--depth_idx", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--save_every_epoch", action="store_true")

    parser.add_argument("--train", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--visualize", default=False, action="store_true")
    parser.add_argument("--visualize_raw", default=False, action="store_true")
    parser.add_argument("--model_path", type=str, default="")
    parser.add_argument("--vis_start_idx", type=int, default=0)
    parser.add_argument("--vis_end_idx", type=int, default=3)

    parser.add_argument(
        "--class_weights",
        type=str,
        default="0.1,1.5,15.0,8.0",
        help="Comma-separated class weights for CE loss: background, vertebrae, canal, IVD.",
    )
    parser.add_argument(
        "--dice_weight",
        type=float,
        default=0.5,
        help="Weight of foreground Dice loss.",
    )
    parser.add_argument(
        "--min_foreground_ratio",
        type=float,
        default=0.1,
        help="Keep slices whose foreground ratio is greater than or equal to this threshold for both train and validation.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    dataset = load_spider_dataset(args)
    print(dataset)

    print("\nSemantic label rule:")
    print("0        -> 0  background")
    print("1-9      -> 1  vertebrae")
    print("100      -> 2  spinal canal")
    print("201-209  -> 3  intervertebral discs")
    print(f"Number of classes: {NUM_CLASSES}")

    # calculate_class_distribution(dataset, split="train", min_foreground_ratio=args.min_foreground_ratio)
    # if "validation" in dataset:
    #     calculate_class_distribution(dataset, split="validation", min_foreground_ratio=args.min_foreground_ratio)

    if args.visualize_raw:
        visualize_raw_mask(dataset, split="train", sample_idx=0, depth_idx=args.depth_idx)

    class_weights = parse_class_weights(args.class_weights)

    model = SimpleUNet(in_channels=1, n_classes=NUM_CLASSES).to(device)
    best_model_path = None

    if args.train:
        best_model_path = train(
            model=model,
            dataset=dataset,
            device=device,
            models_dir=args.models_dir,
            n_epochs=args.epochs,
            depth_idx=args.depth_idx,
            lr=args.lr,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            weight_decay=args.weight_decay,
            save_every_epoch=args.save_every_epoch,
            class_weights=class_weights,
            dice_weight=args.dice_weight,
            min_foreground_ratio=args.min_foreground_ratio,
        )

    model_path = args.model_path or best_model_path

    if args.visualize:
        if model_path:
            print(f"Loading checkpoint: {model_path}")
            model = load_checkpoint(model_path, device)
        else:
            print("Warning: no model_path provided. Visualizing current/random model weights.")

        visualize_predictions(
            model=model,
            dataset=dataset,
            device=device,
            depth_idx=args.depth_idx,
            start_idx=args.vis_start_idx,
            end_idx=args.vis_end_idx,
        )


if __name__ == "__main__":
    main()
