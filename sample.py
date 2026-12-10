"""Usage: python sample.py runs/<name> [--n 100] [--out samples] [--device cpu]

Loads config.yaml and ckpt.pt from a run folder and saves a grid of samples to <out>/<name>/grid.png,
each image labelled with its class as in TensorBoard.
Works with any model whose sample(n) returns images in [0, 1], or (images, labels).
"""
import argparse
import os

import torch
import yaml
from torchvision.utils import make_grid, save_image

from train import build_model
from trainer import draw_labels


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--n", type=int, default=100, help="number of images to sample")
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--nrow", type=int, default=10, help="images per grid row")
    parser.add_argument("--out", default="samples")
    parser.add_argument("--device", default=None, help="overrides the device in the config")
    args = parser.parse_args()

    with open(os.path.join(args.run_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    device = args.device or cfg["device"]
    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(torch.load(os.path.join(args.run_dir, "ckpt.pt"), map_location=device)["model"])
    model.eval()

    out_dir = os.path.join(args.out, cfg["name"])
    os.makedirs(out_dir, exist_ok=True)
    all_imgs = []
    for i in range(0, args.n, args.batch_size):
        out = model.sample(min(args.batch_size, args.n - i))
        imgs, labels = out if isinstance(out, tuple) else (out, None)
        imgs = imgs.clamp(0, 1).cpu()
        all_imgs.append(draw_labels(imgs, labels) if labels is not None else imgs)
    path = os.path.join(out_dir, "grid.png")
    save_image(make_grid(torch.cat(all_imgs), nrow=args.nrow, pad_value=0.5), path)
    print(f"saved {args.n} samples to {path}")


if __name__ == "__main__":
    main()