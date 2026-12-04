import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import optuna
import polars as pl
import torch

from torch.utils.data import DataLoader, RandomSampler

from datasets import SequentialDataset
from sasrec import SASRec
from train import train_epoch, evaluate


SEED = 42

MAX_LENGTH = 256
BATCH_SIZE = 128
CHUNK_SIZE = 4096
STRIDE = 128

VAL_EVERY = 2
PATIENCE = 7
K = 10

DEVICE = torch.device("cuda")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hours", type=float, default=7)
    parser.add_argument("--workers", type=int, default=4)

    parser.add_argument(
        "--study-name",
        default="sasrec",
    )

    parser.add_argument(
        "--compile-mode",
        choices=["eager", "default", "reduce-overhead"],
        default="default",
    )

    args = parser.parse_args()

    output_dir = Path("results") / args.study_name
    output_dir.mkdir(parents=True, exist_ok=True)

    num_items = (
        pl.scan_parquet("data/processed/train.parquet")
        .select(pl.col("track_id").max())
        .collect()
        .item()
        + 1
    )

    train_dataset = SequentialDataset(
        split="train",
        max_length=MAX_LENGTH,
        stride=STRIDE,
    )

    val_dataset = SequentialDataset(
        split="validation",
        max_length=MAX_LENGTH,
        stride=STRIDE,
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_sampler = RandomSampler(
        train_dataset,
        generator=generator,
    )

    loader_kwargs = {
        "batch_size": BATCH_SIZE,
        "num_workers": args.workers,
        "pin_memory": True,
        "persistent_workers": args.workers > 0,
    }

    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        **loader_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_kwargs,
    )

    def objective(trial):
        set_seed(SEED)
        generator.manual_seed(SEED)

        torch.cuda.empty_cache()


        embedding_dim = trial.suggest_categorical("embedding_dim", [256])
        learning_rate = trial.suggest_float("learning_rate", 5e-5, 2e-4, log=True)
        weight_decay = trial.suggest_categorical("weight_decay", [0.01])
        dropout = trial.suggest_float("dropout", 0.05, 0.20)
        n_negatives = trial.suggest_categorical("n_negatives", [64])
        num_blocks = trial.suggest_categorical("num_blocks", [2])

        print(
            f"\nTrial {trial.number}: "
            f"{trial.params}",
            flush=True,
        )


        raw_model = SASRec(
            num_items=num_items,
            max_length=MAX_LENGTH,
            embedding_dim=embedding_dim,
            num_heads=1,
            num_blocks=num_blocks,
            dropout=dropout,
        ).to(DEVICE)

        optimizer = torch.optim.AdamW(
            raw_model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            fused=True,
        )

        if args.compile_mode == "eager":
            model = raw_model
        else:
            model = torch.compile(
                raw_model,
                mode=args.compile_mode,
            )

        checkpoint_path = (
            output_dir / f"trial_{trial.number}.pt"
        )

        best_ndcg = -float("inf")
        best_epoch = 0
        best_hr = 0.0

        epochs_without_improvement = 0


        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()

            train_loss = train_epoch(
                model,
                train_loader,
                optimizer,
                DEVICE,
                use_amp=True,
                n_negatives=n_negatives,
            )

            train_time = time.perf_counter() - start

            if not math.isfinite(train_loss):
                raise optuna.TrialPruned(
                    "Non-finite training loss"
                )

            print(
                f"Trial {trial.number} | "
                f"Epoch {epoch}/{args.epochs} | "
                f"Loss: {train_loss:.4f} | "
                f"Train: {train_time:.1f}s",
                flush=True,
            )

            if (
                epoch % VAL_EVERY != 0
                and epoch != args.epochs
            ):
                continue


            start = time.perf_counter()

            metrics = evaluate(
                model,
                val_loader,
                DEVICE,
                k=K,
                chunk_size=CHUNK_SIZE,
            )

            val_time = time.perf_counter() - start

            ndcg = metrics[f"ndcg@{K}"]
            hr = metrics[f"hr@{K}"]

            if not math.isfinite(ndcg):
                raise optuna.TrialPruned(
                    "Non-finite validation metric"
                )

            print(
                f"Validation | "
                f"HR@{K}: {hr:.4f} | "
                f"NDCG@{K}: {ndcg:.4f} | "
                f"Val: {val_time:.1f}s",
                flush=True,
            )


            if ndcg > best_ndcg:
                best_ndcg = ndcg
                best_hr = hr
                best_epoch = epoch

                epochs_without_improvement = 0

                torch.save(
                    raw_model.state_dict(),
                    checkpoint_path,
                )

                trial.set_user_attr(
                    "best_epoch", best_epoch
                )
                trial.set_user_attr(
                    "best_hr", best_hr
                )
                trial.set_user_attr(
                    "best_ndcg", best_ndcg
                )
                trial.set_user_attr(
                    "checkpoint", str(checkpoint_path)
                )

            else:
                epochs_without_improvement += 1


            trial.report(ndcg, step=epoch)

            if trial.should_prune():
                raise optuna.TrialPruned()


            if epochs_without_improvement >= PATIENCE:
                print("Early stopping")
                break

        return best_ndcg


    study = optuna.create_study(
        study_name=args.study_name,
        storage=f"sqlite:///{output_dir}/optuna.db",
        load_if_exists=True,
        direction="maximize",

        sampler=optuna.samplers.TPESampler(
            seed=SEED,
            n_startup_trials=5,
            multivariate=True,
        ),

        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=10,
            n_warmup_steps=20,
            interval_steps=2,
        ),
    )


    if len(study.trials) == 0:
        study.enqueue_trial({
            "embedding_dim": 256,
            "learning_rate": 0.00010643041939312233,
            "weight_decay": 0.01,
            "dropout": 0.11740286188419334,
            "n_negatives": 64,
            "num_blocks": 2,
        })

    def save_best(study, trial):
        if trial.state != optuna.trial.TrialState.COMPLETE:
            return

        best = study.best_trial

        result = {
            "trial": best.number,
            "ndcg": best.value,
            "params": best.params,
            "user_attrs": best.user_attrs,
            "fixed_params": {
                "max_length": MAX_LENGTH,
                "stride": STRIDE,
                "batch_size": BATCH_SIZE,
                "num_heads": 1,
                "seed": SEED,
                "max_epochs": args.epochs,
                "val_every": VAL_EVERY,
                "patience": PATIENCE,
                "compile_mode": args.compile_mode,
            },
        }

        with open(
            output_dir / "best_config.json",
            "w",
        ) as file:
            json.dump(result, file, indent=4)

    study.optimize(
        objective,
        n_trials=args.trials,
        timeout=args.hours * 3600,
        n_jobs=1,
        gc_after_trial=True,
        catch=(torch.OutOfMemoryError,),
        callbacks=[save_best],
    )

    print("\nBest trial:", study.best_trial.number)
    print("Best NDCG:", study.best_value)
    print("Best parameters:", study.best_params)


if __name__ == "__main__":
    main()