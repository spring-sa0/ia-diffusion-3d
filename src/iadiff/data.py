# src/iadiff/data.py
from __future__ import annotations
from pathlib import Path
from typing import Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from monai.data import CacheDataset
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    ScaleIntensityRanged,
    CropForegroundd,
    RandSpatialCropd,
    RandFlipd,
)


class Oasis3DDataset(Dataset):
    """
    Dataset simple pour volumes IRM 3D.
    CSV attendu : subject_id, img_path
    """

    def __init__(self, csv_file: Path, transforms=None):
        self.df = pd.read_csv(csv_file)
        self.transforms = transforms

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        data = {"image": row.img_path}
        if self.transforms:
            data = self.transforms(data)
        x = data["image"].float()
        return {"x": x}


def build_transforms(a_min: float, a_max: float, patch_size: Tuple[int, int, int]):
    return Compose(
        [
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            ScaleIntensityRanged(
                keys=["image"],
                a_min=a_min,
                a_max=a_max,
                b_min=0.0,
                b_max=1.0,
                clip=True,
            ),
            CropForegroundd(keys=["image"], source_key="image"),
            RandSpatialCropd(
                keys=["image"], roi_size=patch_size, random_center=True, random_size=False
            ),
            RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
        ]
    )


def make_dataloaders(cfg):
    train_csv = Path(cfg.paths.splits_dir) / "train.csv"
    val_csv = Path(cfg.paths.splits_dir) / "val.csv"
    test_csv = Path(cfg.paths.splits_dir) / "test.csv"

    t = build_transforms(cfg.data.a_min, cfg.data.a_max, tuple(cfg.data.patch_size))

    train_ds = CacheDataset(
        Oasis3DDataset(train_csv), transform=t, cache_rate=cfg.data.cache_rate
    )
    val_ds = CacheDataset(Oasis3DDataset(val_csv), transform=t, cache_rate=0.0)
    test_ds = CacheDataset(Oasis3DDataset(test_csv), transform=t, cache_rate=0.0)

    def loader(ds, shuffle: bool):
        return DataLoader(
            ds,
            batch_size=cfg.data.batch_size,
            shuffle=shuffle,
            num_workers=cfg.data.num_workers,
            pin_memory=True,
            persistent_workers=True,
        )

    return loader(train_ds, True), loader(val_ds, False), loader(test_ds, False)
