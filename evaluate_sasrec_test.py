import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description='Evaluate three frozen SASRec checkpoints on the same held-out split.')
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    project = args.project.resolve()
    os.chdir(project)
    sys.path.insert(0, str(project))

    import polars as pl
    import torch
    from torch.utils.data import DataLoader

    from datasets import SequentialDataset
    from sasrec import SASRec
    from train import evaluate

    num_items = pl.scan_parquet("data/processed/train.parquet").select(
        pl.col("track_id").max()
    ).collect().item() + 1
    test = SequentialDataset(split="test", max_length=256, stride=128)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(
        test,
        batch_size=128,
        shuffle=False,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=device.type == "cuda",
    )
    candidates = [
        ("Базовый SASRec", Path("results/sasrec/trial_0.pt"), 64, 2, 0.2),
        ("Первый поиск, trial 25", Path("results/sasrec/trial_25.pt"),
         256, 2, 0.11740286188419334),
        ("Уточнение, trial 3", Path("results/sasrec_refine/trial_3.pt"),
         256, 2, 0.0733991780504304),
    ]

    results = []
    print(f"Устройство: {device}. Окон в test: {len(test)}.", flush=True)
    for name, checkpoint, dimension, blocks, dropout in candidates:
        print(f"Оценка {name}: {checkpoint}", flush=True)
        model = SASRec(
            num_items=num_items,
            max_length=256,
            embedding_dim=dimension,
            num_heads=1,
            num_blocks=blocks,
            dropout=dropout,
        )
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        model.to(device)
        metrics = evaluate(model, loader, device, k=10, chunk_size=512)
        results.append({"model": name, "checkpoint": str(checkpoint), **metrics})
        print(f"{name} | HR@10: {metrics['hr@10']:.5f} | "
              f"NDCG@10: {metrics['ndcg@10']:.5f}", flush=True)
        del model

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
