"""
segmentation_demo.py
====================
Run both segmentation algorithms of ``image_segmentation.py`` on an image and save
the results as PNG files (original, edge-based, KNN colour, comparison).

Usage:
    python segmentation_demo.py path/to/image.jpg
    python segmentation_demo.py path/to/image.jpg -o results --threshold 0.12

Requirements: numpy, pillow
"""

import argparse
import os

import numpy as np
from PIL import Image

import image_segmentation as seg


def pad_to_height(img: np.ndarray, height: int) -> np.ndarray:
    """Pad an image at the bottom so all panels have the same height."""
    if img.shape[0] == height:
        return img
    pad = np.zeros((height - img.shape[0], img.shape[1], 3), dtype=np.uint8)
    return np.vstack([img, pad])


def side_by_side(images: list[np.ndarray], gap: int = 6) -> np.ndarray:
    height = max(im.shape[0] for im in images)
    panels = [pad_to_height(im, height) for im in images]
    separator = np.full((height, gap, 3), 255, dtype=np.uint8)
    pieces: list[np.ndarray] = []
    for i, panel in enumerate(panels):
        if i:
            pieces.append(separator)
        pieces.append(panel)
    return np.hstack(pieces)


def main() -> None:
    parser = argparse.ArgumentParser(description="Segmentation demo")
    parser.add_argument("image", help="input JPG / PNG (RGB or grayscale)")
    parser.add_argument("-o", "--outdir", default="segmentation_results")
    parser.add_argument("--threshold", type=float, default=0.12,
                        help="strong Sobel edge threshold, 0..1 (default 0.12)")
    parser.add_argument("--min-area", type=int, default=300,
                        help="minimum object area in pixels (default 300)")
    parser.add_argument("--n-colors", type=int, default=5,
                        help="number of KNN colour classes (default 5)")
    parser.add_argument("--k", type=int, default=7,
                        help="number of KNN neighbours (default 7)")
    args = parser.parse_args()

    original = np.asarray(Image.open(args.image).convert("RGB"))
    os.makedirs(args.outdir, exist_ok=True)

    print("image size:", original.shape)

    labels_e, result_e = seg.edge_based_segmentation(
        original, threshold=args.threshold, min_area=args.min_area)
    print(f"edge-based segmentation : {int(labels_e.max())} object(s) found")

    labels_k, result_k = seg.knn_color_segmentation(
        original, k=args.k, n_colors=args.n_colors)
    print(f"KNN colour segmentation : {int(labels_k.max())} colour region(s) found")

    Image.fromarray(result_e).save(os.path.join(args.outdir, "edge_based.png"))
    Image.fromarray(result_k).save(os.path.join(args.outdir, "knn_color.png"))
    Image.fromarray(side_by_side([original, result_e, result_k])).save(
        os.path.join(args.outdir, "comparison.png"))

    print("saved to:", os.path.abspath(args.outdir))


if __name__ == "__main__":
    main()
