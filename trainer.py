import os
import time
from collections import defaultdict

import torch
import torchvision.transforms.functional as TF
import yaml
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from data import get_dataset


class Trainer:
    """Trains any nn.Module that follows this interface:
    - model(x, label) -> dict of scalar tensors, with the key "loss" being optimized
    - model.sample(n) -> (n, C, H, W) images in [0, 1], or (images, labels) for conditional
      models, in which case each image is drawn with its label   (optional, logged each epoch)
    """

    def __init__(self, model, cfg):
        self.cfg = cfg
        self.device = cfg["device"]
        self.model = model.to(self.device)
        self.opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        self.train_loader = DataLoader(get_dataset(cfg["dataset"], train=True), cfg["batch_size"],
                                       shuffle=True, drop_last=True, num_workers=cfg["num_workers"])
        self.test_loader = DataLoader(get_dataset(cfg["dataset"], train=False), cfg["batch_size"])
        self.dir = os.path.join(cfg["out_dir"], cfg["name"])
        self.writer = SummaryWriter(self.dir)
        self.step, self.epoch = 0, 0
        with open(os.path.join(self.dir, "config.yaml"), "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        n_params = sum(p.numel() for p in model.parameters())
        print(f"run: {self.dir} | device: {self.device} | model: {type(model).__name__} ({n_params / 1e6:.2f}M params)")
        print(f"data: {cfg['dataset']} | train {len(self.train_loader.dataset)} | test {len(self.test_loader.dataset)}"
              f" | {len(self.train_loader)} steps/epoch")

    def train(self):
        steps = len(self.train_loader)
        while self.epoch < self.cfg["epochs"]:
            self.model.train()
            t0 = time.time()
            for i, (x, label) in enumerate(self.train_loader):
                out = self.model(x.to(self.device), label.to(self.device))
                self.opt.zero_grad()
                out["loss"].backward()
                self.opt.step()
                if self.step % self.cfg["log_every"] == 0:
                    for k, v in out.items():
                        self.writer.add_scalar(f"train/{k}", v.item(), self.step)
                    logs = ", ".join(f"{k}={v.item():.4f}" for k, v in out.items())
                    print(f"epoch {self.epoch + 1}/{self.cfg['epochs']} | step {i + 1}/{steps} | {logs}")
                self.step += 1
            self.epoch += 1
            print(f"epoch {self.epoch} done in {time.time() - t0:.1f}s")
            self.evaluate()
            self.save()

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        totals, n = defaultdict(float), 0
        for x, label in self.test_loader:
            out = self.model(x.to(self.device), label.to(self.device))
            for k, v in out.items():
                totals[k] += v.item() * len(x)
            n += len(x)
        for k, v in totals.items():
            self.writer.add_scalar(f"test/{k}", v / n, self.step)
        if hasattr(self.model, "sample"):
            out = self.model.sample(self.cfg["num_samples"])
            imgs, labels = out if isinstance(out, tuple) else (out, None)
            imgs = imgs.clamp(0, 1).cpu()
            if labels is not None:
                imgs = draw_labels(imgs, labels)
            self.writer.add_image("samples", make_grid(imgs, nrow=10, pad_value=0.5), self.step)
        print(f"test: " + ", ".join(f"{k}={v / n:.4f}" for k, v in totals.items()))

    def save(self):
        torch.save({"model": self.model.state_dict(), "opt": self.opt.state_dict(),
                    "step": self.step, "epoch": self.epoch}, os.path.join(self.dir, "ckpt.pt"))

    def load(self, path=None):
        ckpt = torch.load(path or os.path.join(self.dir, "ckpt.pt"), map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.opt.load_state_dict(ckpt["opt"])
        self.step, self.epoch = ckpt["step"], ckpt["epoch"]
        print(f"resumed from epoch {self.epoch}, step {self.step}")


def draw_labels(imgs, labels, scale=2):
    """Upscales each image and writes its label in red in the top-left corner."""
    out = []
    for img, y in zip(imgs, labels):
        pil = TF.to_pil_image(img).convert("RGB")
        pil = pil.resize((pil.width * scale, pil.height * scale), Image.NEAREST)
        ImageDraw.Draw(pil).text((2, 0), str(int(y)), fill=(255, 0, 0))
        out.append(TF.to_tensor(pil))
    return torch.stack(out)