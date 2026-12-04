"""Extract image features for every ForestNet example and cache them to disk.

Two kinds of features are computed from the centre crop (160 x 160 px, ~2.4 km)
of each event's cloud-reduced composite image:

1. Hand-crafted band statistics (input for the random-forest baseline):
   mean, standard deviation and 10th/50th/90th percentile of R, G, B, NIR,
   SWIR1, SWIR2 and NDVI.
2. Deep features (input for the transfer-learning model): the 512-dimensional
   output of an ImageNet-pretrained ResNet-18 with its classification layer
   removed, averaged over four flipped/rotated versions of the image.

The script is resumable: it processes the examples in chunks, saves each chunk
to results/chunks/, skips chunks that already exist and stops cleanly after
--max-seconds. Run it until it reports "all chunks done", then it merges the
chunks into results/features.npz and results/meta.csv.

Usage (from the project folder):
    python src/features.py --data deep/downloads/ForestNetDataset \
        --weights weights/resnet18_a1_0-d63eafa0.pth

Weights: timm's ResNet-18 "a1" ImageNet weights (Wightman et al., 2021),
https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image

CROP = 160
CHUNK = 128
STAT_CHANNELS = ["R", "G", "B", "NIR", "SWIR1", "SWIR2", "NDVI"]
STAT_KINDS = ["mean", "std", "p10", "p50", "p90"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_with_retry(fn, path, tries=5):
    """Files on a synced folder occasionally fail to read on the first try."""
    for i in range(tries):
        try:
            return fn(path)
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(0.5 * (i + 1))


def load_example(data_dir, example_path):
    """Return the visible (R, G, B) and infrared (NIR, SWIR1, SWIR2) composites as float32."""
    img_dir = data_dir / example_path / "images"
    rgb = read_with_retry(lambda p: np.asarray(Image.open(p).convert("RGB")), img_dir / "visible" / "composite.png")
    ir = read_with_retry(np.load, img_dir / "infrared" / "composite.npy")
    return rgb.astype(np.float32), ir.astype(np.float32)


def centre_crop(a, size=CROP):
    """Crop the central size x size pixels; the forest-loss event is centred in every image."""
    h, w = a.shape[:2]
    top, left = (h - size) // 2, (w - size) // 2
    return a[top:top + size, left:left + size]


def band_statistics(rgb, ir):
    """Summary statistics per band, plus NDVI = (NIR - Red) / (NIR + Red)."""
    red, nir = rgb[..., 0], ir[..., 0]
    ndvi = (nir - red) / (nir + red + 1e-6)
    channels = np.concatenate([rgb, ir, ndvi[..., None]], axis=2).reshape(-1, 7)
    return np.concatenate([
        channels.mean(axis=0),
        channels.std(axis=0),
        np.percentile(channels, [10, 50, 90], axis=0).ravel(),
    ]).astype(np.float32)


def stat_feature_names():
    names = [f"{c}_mean" for c in STAT_CHANNELS] + [f"{c}_std" for c in STAT_CHANNELS]
    for q in ["p10", "p50", "p90"]:
        names += [f"{c}_{q}" for c in STAT_CHANNELS]
    return names


def build_backbone(weights_path):
    """ImageNet-pretrained ResNet-18 with the final classification layer removed (512-d output)."""
    model = torchvision.models.resnet18(weights=None)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    model.fc = torch.nn.Identity()
    return model.eval()


def to_tensor(rgb_crop, lo, hi):
    """Stretch the (dark) composite to [0, 1] with fixed dataset-wide percentiles, then ImageNet-normalise."""
    x = np.clip((rgb_crop - lo) / (hi - lo), 0, 1)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


@torch.no_grad()
def embed(model, batch):
    """Average the embedding over 4 views (original, flips, 180-degree rotation): top-down imagery has no 'up'."""
    views = [batch, batch.flip(-1), batch.flip(-2), batch.flip(-1).flip(-2)]
    return torch.stack([model(v) for v in views]).mean(0).numpy()


def load_meta(data_dir):
    frames = [pd.read_csv(data_dir / f"{s}.csv").assign(split=s) for s in ["train", "val", "test"]]
    return pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="deep/downloads/ForestNetDataset", type=Path)
    ap.add_argument("--weights", default="weights/resnet18_a1_0-d63eafa0.pth", type=Path)
    ap.add_argument("--out", default="results", type=Path)
    ap.add_argument("--max-seconds", default=1e9, type=float)
    args = ap.parse_args()
    start = time.time()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    chunk_dir = args.out / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    meta = load_meta(args.data)

    # Dataset-wide contrast stretch for the CNN input, from 300 training images (training data only)
    stretch_file = args.out / "rgb_stretch.npy"
    if stretch_file.exists():
        lo, hi = np.load(stretch_file)
    else:
        sample = meta[meta.split == "train"].sample(300, random_state=0)
        pix = np.concatenate([centre_crop(load_example(args.data, p)[0]).reshape(-1, 3)[::7]
                              for p in sample.example_path])
        lo, hi = np.percentile(pix, 1, axis=0), np.percentile(pix, 99, axis=0)
        np.save(stretch_file, np.stack([lo, hi]))
    lo, hi = lo.astype(np.float32), hi.astype(np.float32)

    model = build_backbone(args.weights)
    n_chunks = int(np.ceil(len(meta) / CHUNK))
    for c in range(n_chunks):
        f = chunk_dir / f"chunk_{c:03d}.npz"
        if f.exists():
            continue
        if time.time() - start > args.max_seconds:
            print(f"stopping early: {len(list(chunk_dir.glob('*.npz')))}/{n_chunks} chunks done")
            return
        rows = meta.iloc[c * CHUNK:(c + 1) * CHUNK]
        stats, tensors = [], []
        for p in rows.example_path:
            rgb, ir = load_example(args.data, p)
            rgb, ir = centre_crop(rgb), centre_crop(ir)
            stats.append(band_statistics(rgb, ir))
            tensors.append(to_tensor(rgb, lo, hi))
        emb = np.concatenate([embed(model, torch.stack(tensors[i:i + 32])) for i in range(0, len(tensors), 32)])
        np.savez(f, stats=np.stack(stats), emb=emb.astype(np.float32))
        print(f"chunk {c + 1}/{n_chunks} done ({time.time() - start:.0f}s)", flush=True)

    print("all chunks done; merging")
    parts = [np.load(chunk_dir / f"chunk_{c:03d}.npz") for c in range(n_chunks)]
    np.savez_compressed(args.out / "features.npz",
                        stats=np.concatenate([p["stats"] for p in parts]),
                        emb=np.concatenate([p["emb"] for p in parts]),
                        stat_names=np.array(stat_feature_names()))
    meta.to_csv(args.out / "meta.csv", index=False)
    print(f"saved {args.out / 'features.npz'} and {args.out / 'meta.csv'}")


if __name__ == "__main__":
    main()
