import random

import numpy as np
import polars as pl
import torch

from torch.utils.data import DataLoader

from datasets import SequentialDataset
from sasrec import SASRec
from train import train, evaluate


if __name__ == '__main__':

    seed = 42

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )

    print('Device:', device)

    num_items = (
        pl.scan_parquet('data/processed/train.parquet')
        .select(pl.col('track_id').max())
        .collect()
        .item() + 1
    )

    train_dataset = SequentialDataset(
        split='train',
        max_length=256,
        stride=128
    )

    val_dataset = SequentialDataset(
        split='validation',
        max_length=256,
        stride=128
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=128,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    model = SASRec(
        num_items=num_items,
        max_length=256,
        embedding_dim=64,
        num_heads=1,
        num_blocks=2,
        dropout=0.2
    )

    model = torch.compile(
        model,
        mode="reduce-overhead",
    )

    history = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=0.001,
        max_epochs=30,
        patience=3,
        k=10,
        chunk_size=256,
    )