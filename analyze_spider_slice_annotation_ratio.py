"""
Analyze annotation ratio distribution for all slices in the SPIDER dataset.

This script computes, for every slice in a selected split:
1. foreground ratio = foreground pixels / total image pixels
2. per-class ratios for vertebrae, spinal canal, and intervertebral discs

Semantic mapping:
0        -> 0 background
1-9      -> 1 vertebrae
100      -> 2 spinal canal
201-209  -> 3 intervertebral discs

Example:
python analyze_spider_slice_annotation_ratio.py ^
  --local_dataset_dir "E:\\pycharmProject\\SPIDER\\dataset" ^
  --split train ^
  --save_csv "E:\\pycharmProject\\SPIDER\\slice_annotation_ratio_train.csv" ^
  --save_fig "E:\\pycharmProject\\SPIDER\\slice_annotation_ratio_train.png"
"""

import os
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_from_disk


CLASS_NAMES = {
    0: "background",
    1: "vertebrae",
    2: "spinal canal",
    3: "intervertebral discs",
}


def raw_mask_to_semantic(mask_np: np.ndarray) -> np.ndarray:
    """
    Convert SPIDER raw instance labels to 4 semantic labels.

    Raw labels:
        0        background
        1-9      vertebrae
        100      spinal canal
        201-209  intervertebral discs
    """
    semantic = np.zeros_like(mask_np, dtype=np.int64)
    semantic[(mask_np >= 1) & (mask_np <= 9)] = 1
    semantic[mask_np == 100] = 2
    semantic[(mask_np >= 201) & (mask_np <= 209)] = 3
    return semantic


def analyze_split(dataset, split="train"):
    rows = []
    split_data = dataset[split]

    print(f"Analyzing split: {split}")
    print(f"Number of 3D MRI volumes / series: {len(split_data)}")

    for sample_idx in range(len(split_data)):
        sample = split_data[sample_idx]
        n_slices = len(sample["mask"])

        for depth_idx in range(n_slices):
            raw_mask_np = np.array(sample["mask"][depth_idx], dtype=np.int64).squeeze()
            semantic_mask_np = raw_mask_to_semantic(raw_mask_np)

            total_pixels = semantic_mask_np.size

            background_pixels = int(np.sum(semantic_mask_np == 0))
            vertebrae_pixels = int(np.sum(semantic_mask_np == 1))
            spinal_canal_pixels = int(np.sum(semantic_mask_np == 2))
            disc_pixels = int(np.sum(semantic_mask_np == 3))
            foreground_pixels = vertebrae_pixels + spinal_canal_pixels + disc_pixels

            rows.append({
                "sample_idx": sample_idx,
                "depth_idx": depth_idx,
                "total_pixels": total_pixels,
                "background_pixels": background_pixels,
                "foreground_pixels": foreground_pixels,
                "vertebrae_pixels": vertebrae_pixels,
                "spinal_canal_pixels": spinal_canal_pixels,
                "disc_pixels": disc_pixels,
                "background_ratio": background_pixels / total_pixels,
                "foreground_ratio": foreground_pixels / total_pixels,
                "vertebrae_ratio": vertebrae_pixels / total_pixels,
                "spinal_canal_ratio": spinal_canal_pixels / total_pixels,
                "disc_ratio": disc_pixels / total_pixels,
                "has_foreground": foreground_pixels > 0,
            })

    return pd.DataFrame(rows)


def print_summary(df: pd.DataFrame):
    print("\n========== Summary ==========")
    print(f"Total slices: {len(df)}")
    print(f"Slices with foreground: {int(df['has_foreground'].sum())}")
    print(f"Slices without foreground: {int((~df['has_foreground']).sum())}")
    print(f"Foreground slice ratio: {df['has_foreground'].mean():.6f}")

    cols = [
        "foreground_ratio",
        "vertebrae_ratio",
        "spinal_canal_ratio",
        "disc_ratio",
    ]

    print("\nRatio statistics:")
    print(df[cols].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]))

    print("\nTop 10 slices by foreground_ratio:")
    top10 = df.sort_values("foreground_ratio", ascending=False).head(10)
    print(top10[[
        "sample_idx",
        "depth_idx",
        "foreground_ratio",
        "vertebrae_ratio",
        "spinal_canal_ratio",
        "disc_ratio",
    ]].to_string(index=False))


def plot_distribution(df: pd.DataFrame, save_fig="", show=True):
    # 1. All slices foreground ratio histogram
    plt.figure(figsize=(10, 6))
    plt.hist(df["foreground_ratio"], bins=80)
    plt.xlabel("Foreground annotation ratio")
    plt.ylabel("Number of slices")
    plt.title("Foreground annotation ratio distribution over all slices")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_fig:
        os.makedirs(os.path.dirname(save_fig), exist_ok=True)
        plt.savefig(save_fig, dpi=200, bbox_inches="tight")
        print(f"Saved figure: {save_fig}")

    if show:
        plt.show()
    else:
        plt.close()

    # 2. Non-empty slices histogram
    non_empty = df[df["foreground_ratio"] > 0]
    plt.figure(figsize=(10, 6))
    plt.hist(non_empty["foreground_ratio"], bins=80)
    plt.xlabel("Foreground annotation ratio")
    plt.ylabel("Number of non-empty slices")
    plt.title("Foreground annotation ratio distribution over non-empty slices")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_fig:
        base, ext = os.path.splitext(save_fig)
        path = base + "_non_empty" + ext
        plt.savefig(path, dpi=200, bbox_inches="tight")
        print(f"Saved figure: {path}")

    if show:
        plt.show()
    else:
        plt.close()

    # 3. Per-class ratio boxplot
    plt.figure(figsize=(10, 6))
    plt.boxplot(
        [
            df["vertebrae_ratio"].values,
            df["spinal_canal_ratio"].values,
            df["disc_ratio"].values,
        ],
        labels=["vertebrae", "spinal canal", "IVDs"],
        showfliers=False,
    )
    plt.ylabel("Class annotation ratio")
    plt.title("Per-class annotation ratio distribution")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_fig:
        base, ext = os.path.splitext(save_fig)
        path = base + "_class_boxplot" + ext
        plt.savefig(path, dpi=200, bbox_inches="tight")
        print(f"Saved figure: {path}")

    if show:
        plt.show()
    else:
        plt.close()

    # 4. Foreground ratio sorted curve, useful for choosing top-k / threshold
    sorted_ratios = np.sort(df["foreground_ratio"].values)[::-1]
    plt.figure(figsize=(10, 6))
    plt.plot(np.arange(len(sorted_ratios)), sorted_ratios)
    plt.xlabel("Slice rank sorted by foreground ratio")
    plt.ylabel("Foreground annotation ratio")
    plt.title("Sorted foreground ratio curve")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_fig:
        base, ext = os.path.splitext(save_fig)
        path = base + "_sorted_curve" + ext
        plt.savefig(path, dpi=200, bbox_inches="tight")
        print(f"Saved figure: {path}")

    if show:
        plt.show()
    else:
        plt.close()


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--local_dataset_dir",
        type=str,
        default=r"E:\pycharmProject\SPIDER\dataset",
        help="Path saved by dataset.save_to_disk(...).",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "validation", "test"],
        help="Dataset split to analyze.",
    )

    parser.add_argument(
        "--save_csv",
        type=str,
        default="",
        help="Path to save slice-level annotation ratios as CSV.",
    )

    parser.add_argument(
        "--save_fig",
        type=str,
        default="",
        help="Path to save distribution figure. Other figures use the same prefix.",
    )

    parser.add_argument(
        "--show",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to show figures. Use --no-show when only saving figures.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Loading dataset from: {args.local_dataset_dir}")
    dataset = load_from_disk(args.local_dataset_dir)
    print(dataset)

    if args.split not in dataset:
        raise ValueError(f"Split '{args.split}' not found. Available splits: {list(dataset.keys())}")

    df = analyze_split(dataset, split=args.split)
    print_summary(df)

    if args.save_csv:
        os.makedirs(os.path.dirname(args.save_csv), exist_ok=True)
        df.to_csv(args.save_csv, index=False, encoding="utf-8-sig")
        print(f"Saved CSV: {args.save_csv}")

    plot_distribution(
        df=df,
        save_fig=args.save_fig,
        show=args.show,
    )


if __name__ == "__main__":
    main()
