
import os
import csv
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset as TorchDataset
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from datasets import load_from_disk


NUM_CLASSES = 4
CLASS_NAMES = {
    0: "background",
    1: "vertebrae",
    2: "spinal canal",
    3: "intervertebral discs",
}


def raw_mask_to_semantic(mask_np: np.ndarray) -> np.ndarray:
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

        x = self.encode_last(x)

        x = self.decode_1(x, skip=x4)
        x = self.decode_2(x, skip=x3)
        x = self.decode_3(x, skip=x2)
        x = self.decode_4(x, skip=x1)
        return self.decode_last(x)


# 修复上面 forward 中变量写错的问题
SimpleUNet.forward = lambda self, x: (
    (lambda x1, x2, x3, x4:
        self.decode_last(
            self.decode_4(
                self.decode_3(
                    self.decode_2(
                        self.decode_1(self.encode_last(x4), skip=x4),
                        skip=x3
                    ),
                    skip=x2
                ),
                skip=x1
            )
        )
    )(
        self.encode_1(x),
        self.encode_2(self.encode_1(x), maxpool_first=True),
        self.encode_3(self.encode_2(self.encode_1(x), maxpool_first=True), maxpool_first=True),
        self.encode_4(self.encode_3(self.encode_2(self.encode_1(x), maxpool_first=True), maxpool_first=True), maxpool_first=True),
    )
)


def normalize_image(image_np: np.ndarray) -> np.ndarray:
    image_np = image_np.astype(np.float32)
    min_v = float(image_np.min())
    max_v = float(image_np.max())
    if max_v > min_v:
        image_np = (image_np - min_v) / (max_v - min_v)
    else:
        image_np = np.zeros_like(image_np, dtype=np.float32)
    return image_np


def get_slice_by_index(example, depth_idx):
    image_np = np.array(example["image"][depth_idx], dtype=np.float32).squeeze()
    raw_mask_np = np.array(example["mask"][depth_idx], dtype=np.int64).squeeze()

    image_np = normalize_image(image_np)
    semantic_mask_np = raw_mask_to_semantic(raw_mask_np)

    image = torch.tensor(image_np, dtype=torch.float32)[None, :, :]
    mask = torch.tensor(semantic_mask_np, dtype=torch.long)

    return image, mask, raw_mask_np


class SpiderSemanticThresholdSliceDataset(TorchDataset):
    """
    用于评测：
    遍历所有 sample 的所有 slice，只保留 foreground_ratio >= min_foreground_ratio 的切片。
    注意：这里允许同一个 sample 出现多个 slice，因为评测通常需要覆盖全部满足条件的切片。
    """

    def __init__(self, hf_split, min_foreground_ratio=0.1, return_meta=False):
        self.hf_split = hf_split
        self.min_foreground_ratio = min_foreground_ratio
        self.return_meta = return_meta
        self.indices = []

        total_slices = 0

        for sample_idx in range(len(hf_split)):
            sample = hf_split[sample_idx]
            n_slices = len(sample["mask"])

            for depth_idx in range(n_slices):
                raw_mask_np = np.array(sample["mask"][depth_idx], dtype=np.int64).squeeze()
                semantic_mask_np = raw_mask_to_semantic(raw_mask_np)
                foreground_ratio = float(np.mean(semantic_mask_np > 0))
                total_slices += 1

                if foreground_ratio >= min_foreground_ratio:
                    self.indices.append((sample_idx, depth_idx, foreground_ratio))

        print(
            f"Threshold-slice dataset built | "
            f"min_foreground_ratio={min_foreground_ratio} | "
            f"kept_slices={len(self.indices)}/{total_slices}"
        )

        if len(self.indices) > 0:
            ratios = [x[2] for x in self.indices]
            print(
                f"Kept foreground_ratio | "
                f"min={np.min(ratios):.6f}, mean={np.mean(ratios):.6f}, max={np.max(ratios):.6f}"
            )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        sample_idx, depth_idx, foreground_ratio = self.indices[idx]
        image, mask, _ = get_slice_by_index(self.hf_split[sample_idx], depth_idx)

        if self.return_meta:
            return (
                image,
                mask,
                torch.tensor(sample_idx, dtype=torch.long),
                torch.tensor(depth_idx, dtype=torch.long),
                torch.tensor(foreground_ratio, dtype=torch.float32),
            )

        return image, mask


class SpiderSemanticUniqueSampleVisDataset(TorchDataset):
    """
    用于可视化：
    每个测试样本最多只选择一张 slice，避免连续展示同一个样本的不同切片。

    选择规则：
    1. 遍历该 sample 的所有 slice
    2. 只考虑 foreground_ratio >= min_foreground_ratio 的 slice
    3. 从中选择 foreground_ratio 最大的一张作为代表性切片

    返回：
        image, mask, sample_idx, depth_idx, foreground_ratio
    """

    def __init__(self, hf_split, min_foreground_ratio=0.1):
        self.hf_split = hf_split
        self.min_foreground_ratio = min_foreground_ratio
        self.indices = []

        total_slices = 0
        total_valid_slices = 0

        for sample_idx in range(len(hf_split)):
            sample = hf_split[sample_idx]
            n_slices = len(sample["mask"])
            best_item = None

            for depth_idx in range(n_slices):
                raw_mask_np = np.array(sample["mask"][depth_idx], dtype=np.int64).squeeze()
                semantic_mask_np = raw_mask_to_semantic(raw_mask_np)

                foreground_ratio = float(np.mean(semantic_mask_np > 0))
                total_slices += 1

                if foreground_ratio >= min_foreground_ratio:
                    total_valid_slices += 1

                    if best_item is None or foreground_ratio > best_item[2]:
                        best_item = (sample_idx, depth_idx, foreground_ratio)

            if best_item is not None:
                self.indices.append(best_item)

        print(
            f"Unique-sample visualization dataset built | "
            f"min_foreground_ratio={min_foreground_ratio} | "
            f"unique_samples={len(self.indices)}/{len(hf_split)} | "
            f"valid_slices={total_valid_slices}/{total_slices}"
        )

        if len(self.indices) > 0:
            ratios = [x[2] for x in self.indices]
            print(
                f"Selected foreground_ratio | "
                f"min={np.min(ratios):.6f}, mean={np.mean(ratios):.6f}, max={np.max(ratios):.6f}"
            )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        sample_idx, depth_idx, foreground_ratio = self.indices[idx]
        image, mask, _ = get_slice_by_index(self.hf_split[sample_idx], depth_idx)

        return (
            image,
            mask,
            torch.tensor(sample_idx, dtype=torch.long),
            torch.tensor(depth_idx, dtype=torch.long),
            torch.tensor(foreground_ratio, dtype=torch.float32),
        )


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


def update_confusion_matrix(conf_mat, gt, pred, num_classes):
    gt = gt.reshape(-1)
    pred = pred.reshape(-1)

    valid = (gt >= 0) & (gt < num_classes)
    gt = gt[valid]
    pred = pred[valid]

    index = num_classes * gt + pred
    bincount = np.bincount(index, minlength=num_classes ** 2)
    conf_mat += bincount.reshape(num_classes, num_classes)


def compute_metrics_from_confusion(conf_mat):
    total_pixels = conf_mat.sum()
    total_correct = np.trace(conf_mat)

    per_class_metrics = []
    acc_values = []
    precision_values = []
    iou_values = []
    dice_values = []

    for c in range(conf_mat.shape[0]):
        tp = conf_mat[c, c]
        gt_pixels = conf_mat[c, :].sum()
        pred_pixels = conf_mat[:, c].sum()

        fp = pred_pixels - tp
        fn = gt_pixels - tp

        acc = tp / gt_pixels if gt_pixels > 0 else np.nan
        precision = tp / pred_pixels if pred_pixels > 0 else np.nan
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else np.nan
        dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else np.nan

        if not np.isnan(acc):
            acc_values.append(acc)
        if not np.isnan(precision):
            precision_values.append(precision)
        if not np.isnan(iou):
            iou_values.append(iou)
        if not np.isnan(dice):
            dice_values.append(dice)

        per_class_metrics.append({
            "class_id": c,
            "class_name": CLASS_NAMES.get(c, str(c)),
            "gt_pixels": int(gt_pixels),
            "pred_pixels": int(pred_pixels),
            "true_positive_pixels": int(tp),
            "accuracy": None if np.isnan(acc) else float(acc),
            "precision": None if np.isnan(precision) else float(precision),
            "iou": None if np.isnan(iou) else float(iou),
            "dice": None if np.isnan(dice) else float(dice),
        })

    pixel_accuracy = total_correct / total_pixels if total_pixels > 0 else np.nan

    fg_ids = [1, 2, 3]
    fg_acc = [per_class_metrics[c]["accuracy"] for c in fg_ids if per_class_metrics[c]["accuracy"] is not None]
    fg_iou = [per_class_metrics[c]["iou"] for c in fg_ids if per_class_metrics[c]["iou"] is not None]
    fg_dice = [per_class_metrics[c]["dice"] for c in fg_ids if per_class_metrics[c]["dice"] is not None]

    summary = {
        "pixel_accuracy": None if np.isnan(pixel_accuracy) else float(pixel_accuracy),
        "mean_class_accuracy": float(np.mean(acc_values)) if acc_values else None,
        "mean_precision": float(np.mean(precision_values)) if precision_values else None,
        "mean_iou": float(np.mean(iou_values)) if iou_values else None,
        "mean_dice": float(np.mean(dice_values)) if dice_values else None,
        "foreground_mean_accuracy": float(np.mean(fg_acc)) if fg_acc else None,
        "foreground_mean_iou": float(np.mean(fg_iou)) if fg_iou else None,
        "foreground_mean_dice": float(np.mean(fg_dice)) if fg_dice else None,
    }

    return per_class_metrics, summary


def evaluate_model(model, data_loader, device, num_classes=NUM_CLASSES):
    conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)
    model.eval()

    with torch.no_grad():
        for batch in data_loader:
            if len(batch) == 5:
                images, masks, _, _, _ = batch
            else:
                images, masks = batch

            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            update_confusion_matrix(
                conf_mat=conf_mat,
                gt=masks.cpu().numpy().astype(np.int64),
                pred=preds.cpu().numpy().astype(np.int64),
                num_classes=num_classes,
            )

    return conf_mat, *compute_metrics_from_confusion(conf_mat)


def print_metrics(per_class_metrics, summary_metrics):
    print("\nPer-class metrics:")
    print("-" * 105)
    print(f"{'ID':<4} {'Class':<24} {'GT pixels':>12} {'Pred pixels':>12} {'Acc':>10} {'Prec':>10} {'IoU':>10} {'Dice':>10}")
    print("-" * 105)

    for m in per_class_metrics:
        acc = "nan" if m["accuracy"] is None else f"{m['accuracy']:.4f}"
        precision = "nan" if m["precision"] is None else f"{m['precision']:.4f}"
        iou = "nan" if m["iou"] is None else f"{m['iou']:.4f}"
        dice = "nan" if m["dice"] is None else f"{m['dice']:.4f}"

        print(
            f"{m['class_id']:<4} {m['class_name']:<24} "
            f"{m['gt_pixels']:>12} {m['pred_pixels']:>12} "
            f"{acc:>10} {precision:>10} {iou:>10} {dice:>10}"
        )

    print("-" * 105)
    print("Summary:")
    for k, v in summary_metrics.items():
        print(f"  {k}: {'nan' if v is None else f'{v:.4f}'}")


def save_metrics_csv(per_class_metrics, summary_metrics, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "class_id", "class_name", "gt_pixels", "pred_pixels",
            "true_positive_pixels", "accuracy", "precision", "iou", "dice"
        ])

        for m in per_class_metrics:
            writer.writerow([
                m["class_id"], m["class_name"], m["gt_pixels"],
                m["pred_pixels"], m["true_positive_pixels"],
                m["accuracy"], m["precision"], m["iou"], m["dice"]
            ])

        writer.writerow([])
        writer.writerow(["summary_metric", "value"])
        for k, v in summary_metrics.items():
            writer.writerow([k, v])

    print(f"Saved metrics CSV: {save_path}")


def get_semantic_cmap():
    return ListedColormap(["black", "tab:blue", "tab:green", "tab:red"])


def visualize_one(model, vis_dataset, vis_idx, device, save_dir="", show=True, split_name="test"):
    image, mask, sample_idx, depth_idx, foreground_ratio = vis_dataset[vis_idx]

    image = image.to(device)
    mask = mask.to(device)

    model.eval()
    with torch.no_grad():
        output = model(image[None, :, :, :])
        pred = torch.argmax(output, dim=1).squeeze(0)

    image_np = image.cpu().squeeze().numpy()
    mask_np = mask.cpu().numpy()
    pred_np = pred.cpu().numpy()
    error_np = (mask_np != pred_np).astype(np.int64)

    sample_idx = int(sample_idx)
    depth_idx = int(depth_idx)
    foreground_ratio = float(foreground_ratio)

    cmap = get_semantic_cmap()
    error_cmap = ListedColormap(["black", "yellow"])

    fig, ax = plt.subplots(1, 4, figsize=(18, 7))

    ax[0].imshow(image_np, cmap="gray", origin="lower")
    ax[0].set_title(
        f"MRI image\n{split_name} sample={sample_idx}, depth={depth_idx}\n"
        f"foreground_ratio={foreground_ratio:.4f}"
    )

    ax[1].imshow(image_np, cmap="gray", origin="lower")
    ax[1].imshow(mask_np, cmap=cmap, vmin=0, vmax=NUM_CLASSES - 1, origin="lower", alpha=0.65)
    ax[1].set_title(f"Ground truth\nlabels={np.unique(mask_np).tolist()}")

    ax[2].imshow(image_np, cmap="gray", origin="lower")
    ax[2].imshow(pred_np, cmap=cmap, vmin=0, vmax=NUM_CLASSES - 1, origin="lower", alpha=0.65)
    ax[2].set_title(f"Prediction\nlabels={np.unique(pred_np).tolist()}")

    ax[3].imshow(image_np, cmap="gray", origin="lower")
    ax[3].imshow(error_np, cmap=error_cmap, vmin=0, vmax=1, origin="lower", alpha=0.65)
    ax[3].set_title("Error map\nyellow = wrong")

    for a in ax:
        a.axis("off")

    fig.suptitle(
        "0=background, 1=vertebrae, 2=spinal canal, 3=intervertebral discs",
        fontsize=10,
    )
    plt.tight_layout()

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(
            save_dir,
            f"{split_name}_vis{vis_idx}_sample{sample_idx}_depth{depth_idx}_fg{foreground_ratio:.3f}.png",
        )
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved visualization: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def visualize_range(model, vis_dataset, split, device, start_idx=0, end_idx=3, save_dir="", show=True):
    end_idx = min(end_idx, len(vis_dataset))

    for vis_idx in range(start_idx, end_idx):
        visualize_one(
            model=model,
            vis_dataset=vis_dataset,
            vis_idx=vis_idx,
            device=device,
            save_dir=save_dir,
            show=show,
            split_name=split,
        )


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--local_dataset_dir", type=str, default=r"E:\pycharmProject\SPIDER\dataset")
    parser.add_argument("--model_path", type=str, default=r"E:\pycharmProject\SPIDER\Models\UNet_SPIDER_best.pt")
    parser.add_argument("--split", type=str, default="test", choices=["train", "validation", "test"])

    parser.add_argument(
        "--min_foreground_ratio",
        type=float,
        default=0.1,
        help="Only evaluate and visualize slices whose foreground ratio is >= this value.",
    )

    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])

    parser.add_argument("--visualize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vis_start_idx", type=int, default=0)
    parser.add_argument("--vis_end_idx", type=int, default=3)
    parser.add_argument("--save_dir", type=str, default="")
    parser.add_argument("--show", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--metrics_csv", type=str, default="")

    return parser.parse_args()


def main():
    args = parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print("Device:", device)

    print(f"Loading dataset from: {args.local_dataset_dir}")
    dataset = load_from_disk(args.local_dataset_dir)
    print(dataset)

    if args.split not in dataset:
        raise ValueError(f"Split '{args.split}' not found. Available splits: {list(dataset.keys())}")

    print(f"Loading checkpoint from: {args.model_path}")
    model = load_checkpoint(args.model_path, device)

    print(f"Using split: {args.split}")
    print(f"Using min_foreground_ratio: {args.min_foreground_ratio}")
    print("Semantic label rule:")
    print("  0        -> 0 background")
    print("  1-9      -> 1 vertebrae")
    print("  100      -> 2 spinal canal")
    print("  201-209  -> 3 intervertebral discs")

    # Evaluation: use all slices that satisfy threshold.
    eval_dataset = SpiderSemanticThresholdSliceDataset(
        dataset[args.split],
        min_foreground_ratio=args.min_foreground_ratio,
        return_meta=False,
    )

    if len(eval_dataset) == 0:
        raise ValueError(
            f"No slice found with foreground_ratio >= {args.min_foreground_ratio}. "
            f"Please lower --min_foreground_ratio."
        )

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    conf_mat, per_class_metrics, summary_metrics = evaluate_model(
        model=model,
        data_loader=eval_loader,
        device=device,
        num_classes=NUM_CLASSES,
    )

    print("\nConfusion matrix: rows=ground truth, columns=prediction")
    print(conf_mat)
    print_metrics(per_class_metrics, summary_metrics)

    if args.metrics_csv:
        save_metrics_csv(per_class_metrics, summary_metrics, args.metrics_csv)

    if args.visualize:
        # Visualization: one representative slice per test sample.
        vis_dataset = SpiderSemanticUniqueSampleVisDataset(
            dataset[args.split],
            min_foreground_ratio=args.min_foreground_ratio,
        )

        if len(vis_dataset) == 0:
            raise ValueError(
                f"No sample has a slice with foreground_ratio >= {args.min_foreground_ratio}. "
                f"Please lower --min_foreground_ratio."
            )

        visualize_range(
            model=model,
            vis_dataset=vis_dataset,
            split=args.split,
            device=device,
            start_idx=args.vis_start_idx,
            end_idx=args.vis_end_idx,
            save_dir=args.save_dir,
            show=args.show,
        )


if __name__ == "__main__":
    main()
