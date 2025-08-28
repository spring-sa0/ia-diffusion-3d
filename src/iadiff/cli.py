# src/iadiff/cli.py
import typer
import hydra
from omegaconf import DictConfig

from .system import DiffusionSystem
from .data import make_dataloaders

import pytorch_lightning as pl


app = typer.Typer(help="CLI pour IA Diffusion 3D")


@app.command()
def train(cfg_path: str = "configs/default.yaml"):
    """Lancer l'entraînement"""
    @hydra.main(config_path=None, config_name=None)
    def _main(cfg: DictConfig):
        train_loader, val_loader, _ = make_dataloaders(cfg)
        system = DiffusionSystem(cfg)

        trainer = pl.Trainer(**cfg.trainer)
        trainer.fit(system, train_loader, val_loader)

    _main()


@app.command()
def sample(cfg_path: str = "configs/default.yaml", n: int = 4):
    """Générer des échantillons avec un modèle entraîné"""
    import torch
    from pathlib import Path

    @hydra.main(config_path=None, config_name=None)
    def _main(cfg: DictConfig):
        ckpt_path = Path(cfg.paths.ckpt_dir) / "last.ckpt"
        system = DiffusionSystem.load_from_checkpoint(ckpt_path, cfg=cfg)

        with torch.no_grad():
            samples = system.diffusion.sample(n, shape=(1, *cfg.data.patch_size))
            out_dir = Path(cfg.paths.outputs)
            out_dir.mkdir(exist_ok=True, parents=True)
            for i, s in enumerate(samples):
                torch.save(s.cpu(), out_dir / f"sample_{i}.pt")

    _main()
