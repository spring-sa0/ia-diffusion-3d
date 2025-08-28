# src/iadiff/system.py
from __future__ import annotations
import torch
import pytorch_lightning as pl
import torch.nn.functional as F
from torch.optim import Adam

from .models import UNet3D
from .diffusion import GaussianDiffusion


class DiffusionSystem(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters(cfg)

        self.model = UNet3D(
            in_channels=cfg.model.in_channels,
            base_channels=cfg.model.base_channels,
            channel_multipliers=cfg.model.channel_multipliers,
            num_res_blocks=cfg.model.num_res_blocks,
        )
        self.diffusion = GaussianDiffusion(
            model=self.model,
            timesteps=cfg.diffusion.timesteps,
            beta_start=cfg.diffusion.beta_start,
            beta_end=cfg.diffusion.beta_end,
        )

    def training_step(self, batch, batch_idx):
        x = batch["x"]
        loss = self.diffusion.training_losses(x)
        self.log("train/loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x = batch["x"]
        loss = self.diffusion.training_losses(x)
        self.log("val/loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return Adam(
            self.parameters(),
            lr=self.hparams.optim.lr,
            weight_decay=self.hparams.optim.weight_decay,
        )
