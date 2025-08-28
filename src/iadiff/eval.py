# src/iadiff/eval.py
from __future__ import annotations
from pathlib import Path

import torch
import pytorch_lightning as pl
import hydra
from omegaconf import DictConfig
from monai.metrics import PSNRMetric, SSIMMetric

from .system import DiffusionSystem
from .data import make_dataloaders


@hydra.main(config_path=None, config_name=None)
def main(cfg: DictConfig):
    # Charger les dataloaders
    _, _, test_loader = make_dataloaders(cfg)

    # Charger le modèle depuis checkpoint
    ckpt_path = Path(cfg.paths.ckpt_dir) / "last.ckpt"
    system = DiffusionSystem.load_from_checkpoint(ckpt_path, cfg=cfg)
    system.eval()
    system.freeze()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    system.to(device)

    psnr_metric = PSNRMetric(max_val=1.0)
    ssim_metric = SSIMMetric(spatial_dims=3)

    all_psnr, all_ssim = [], []

    with torch.no_grad():
        for batch in test_loader:
            x = batch["x"].to(device)
            # Reconstruire avec un pas de sampling rapide
            x_hat = system.diffusion.sample(n=x.size(0), shape=x.shape[1:])

            psnr_val = psnr_metric(x_hat, x).mean().item()
            ssim_val = ssim_metric(x_hat, x).mean().item()

            all_psnr.append(psnr_val)
            all_ssim.append(ssim_val)

    print("==== Évaluation sur Test ====")
    print(f"PSNR moyen : {sum(all_psnr)/len(all_psnr):.4f}")
    print(f"SSIM moyen : {sum(all_ssim)/len(all_ssim):.4f}")


if __name__ == "__main__":
    main()
