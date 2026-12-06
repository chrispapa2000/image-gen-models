"""Usage: python train.py configs/vae.yaml [--resume]"""
import argparse

import torch
import yaml

from trainer import Trainer
from utils import build_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default='/data-sinno/c.papadim/projects/gen_models/configs/masked_transformer.yaml')
    parser.add_argument("--resume", action="store_true", help="continue from the run's last checkpoint")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    torch.manual_seed(cfg["seed"])
    trainer = Trainer(build_model(cfg["model"]), cfg)
    if args.resume:
        trainer.load()
    trainer.train()