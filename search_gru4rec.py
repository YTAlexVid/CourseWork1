import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import optuna
import polars as pl
import torch
from torch.utils.data import DataLoader, RandomSampler

from gru4rec import GRU4Rec


MAX_LENGTH = 256
STRIDE = 128
K = 10
VAL_EVERY = 2
PATIENCE = 7


def parse_args():
    parser = argparse.ArgumentParser(description='Tune the GRU baseline on validation, then compare it with SASRec on test.')
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--study-name", default="gru4rec")
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--hours", type=float, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="Use a fixed fraction of train windows for a smoke run")
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--sasrec-config", type=Path,
                        default=Path("results/sasrec_refine/best_config.json"))
    args = parser.parse_args()
    if min(args.trials, args.epochs, args.batch_size, args.chunk_size) < 1:
        parser.error("trials, epochs, batch size and chunk size must be positive")
    if args.workers < 0 or not 0 <= args.seed < 2**32:
        parser.error("workers must be non-negative and seed must be in [0, 2**32)")
    if not math.isfinite(args.hours) or args.hours <= 0 or not 0 < args.train_fraction <= 1:
        parser.error("hours must be positive and train fraction must be in (0, 1]")
    if not args.study_name or Path(args.study_name).name != args.study_name or args.study_name == "..":
        parser.error("study name must be a single directory name")
    return args


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_checkpoint(path, model):
    temporary = path.with_suffix(".tmp")
    torch.save(model.state_dict(), temporary)
    temporary.replace(path)


def make_model(num_items, params):
    return GRU4Rec(num_items, params["embedding_dim"], params["num_layers"], params["dropout"])


def load_checkpoint(model, path, device):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device)


def evaluate_test(args, out, num_items, device, make_loader, evaluate):
    from sasrec import SASRec

    config_path = out / "best_config.json"
    if not config_path.is_file():
        raise SystemExit(f"No completed GRU4Rec trial in {out}")
    gru = json.loads(config_path.read_text())
    sas = json.loads(args.sasrec_config.read_text())
    fixed = sas["fixed_params"]
    if (fixed["max_length"], fixed["stride"]) != (MAX_LENGTH, STRIDE):
        raise SystemExit("SASRec and GRU4Rec context lengths or strides differ")
    loader = make_loader("test")

    params = sas["params"]
    sasrec = SASRec(
        num_items=num_items, max_length=MAX_LENGTH,
        embedding_dim=params["embedding_dim"], num_heads=fixed["num_heads"],
        num_blocks=params["num_blocks"], dropout=params["dropout"],
    )
    candidates = [
        ("GRU4Rec", gru["trial"], make_model(num_items, gru["params"]), gru["checkpoint"]),
        ("SASRec", sas["trial"], sasrec, sas["user_attrs"]["checkpoint"]),
    ]
    rows = []
    for name, trial, model, checkpoint in candidates:
        print(f"Testing {name} trial {trial}: {checkpoint}", flush=True)
        load_checkpoint(model, Path(checkpoint), device)
        metrics = evaluate(model, loader, device, k=K, chunk_size=args.chunk_size)
        row = {"model": name, "trial": trial, "checkpoint": checkpoint, **metrics}
        rows.append(row)
        print(json.dumps(row), flush=True)
        model.cpu()
    write_json(out / "test_comparison.json", rows)


def optimize(args, out, num_items, device, make_loader, train_epoch, evaluate):
    fixed = {
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "max_length": MAX_LENGTH, "stride": STRIDE, "val_every": VAL_EVERY,
        "patience": PATIENCE, "train_fraction": args.train_fraction,
        "num_items": num_items,
    }
    settings = out / "settings.json"
    if settings.exists():
        if json.loads(settings.read_text()) != fixed:
            raise SystemExit("Training settings differ from this study. Choose another --study-name.")
    else:
        write_json(settings, fixed)

    generator = torch.Generator()
    train_loader = make_loader("train", generator)
    validation_loader = make_loader("validation")
    study = optuna.create_study(
        study_name=args.study_name,
        storage=f"sqlite:///{out / 'optuna.db'}",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=4),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=4, n_warmup_steps=6, interval_steps=VAL_EVERY,
        ),
    )
    if not study.trials:
        study.enqueue_trial({
            "embedding_dim": 128, "num_layers": 1, "dropout": 0.2,
            "learning_rate": 0.001, "weight_decay": 0.01, "n_negatives": 8,
        })

    def objective(trial):
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        generator.manual_seed(args.seed)
        params = {
            "embedding_dim": trial.suggest_categorical("embedding_dim", [64, 128, 256]),
            "num_layers": trial.suggest_int("num_layers", 1, 2),
            "dropout": trial.suggest_float("dropout", 0.05, 0.40),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
            "weight_decay": trial.suggest_categorical("weight_decay", [0.0, 1e-4, 1e-2]),
            "n_negatives": trial.suggest_categorical("n_negatives", [1, 8, 32, 64]),
        }
        model = make_model(num_items, params).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"],
                                      weight_decay=params["weight_decay"])
        path = out / f"trial_{trial.number}.pt"
        best_ndcg = -math.inf
        stale = 0
        print(f"GRU4Rec trial {trial.number}: {params}", flush=True)
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            loss = train_epoch(model, train_loader, optimizer, device,
                               use_amp=False, n_negatives=params["n_negatives"])
            print(f"Trial {trial.number} epoch {epoch}/{args.epochs} "
                  f"loss={loss:.5f} train={time.perf_counter() - start:.1f}s", flush=True)
            if not math.isfinite(loss):
                raise optuna.TrialPruned("Non-finite training loss")
            if epoch % VAL_EVERY and epoch != args.epochs:
                continue
            start = time.perf_counter()
            metrics = evaluate(model, validation_loader, device, k=K, chunk_size=args.chunk_size)
            ndcg = metrics["ndcg@10"]
            print(f"Validation {metrics} in {time.perf_counter() - start:.1f}s", flush=True)
            if not math.isfinite(ndcg):
                raise optuna.TrialPruned("Non-finite validation metric")
            if ndcg > best_ndcg:
                best_ndcg = ndcg
                stale = 0
                save_checkpoint(path, model)
                trial.set_user_attr("checkpoint", str(path))
                trial.set_user_attr("best_epoch", epoch)
                trial.set_user_attr("best_hr", metrics["hr@10"])
            else:
                stale += 1
            trial.report(ndcg, step=epoch)
            if epoch == args.epochs or stale >= PATIENCE:
                break
            if trial.should_prune():
                raise optuna.TrialPruned()
        return best_ndcg

    def export_best(current_study, _trial=None):
        completed = current_study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        if not completed:
            return
        best = current_study.best_trial
        write_json(out / "best_config.json", {
            "trial": best.number, "ndcg@10": best.value, "hr@10": best.user_attrs["best_hr"],
            "best_epoch": best.user_attrs["best_epoch"], "params": best.params,
            "checkpoint": best.user_attrs["checkpoint"], "fixed_params": fixed,
        })

    export_best(study)
    study.optimize(objective, n_trials=args.trials, timeout=args.hours * 3600, n_jobs=1,
                   catch=(torch.OutOfMemoryError,), gc_after_trial=True, callbacks=[export_best])
    best_path = out / "best_config.json"
    if best_path.is_file():
        print(best_path.read_text(), flush=True)
    else:
        print("No completed trial. Check the trial logs.", flush=True)


def main():
    args = parse_args()
    project = args.project.resolve()
    os.chdir(project)
    sys.path.insert(0, str(project))
    from datasets import SequentialDataset
    from train import evaluate, train_epoch

    out = Path("results") / args.study_name
    out.mkdir(parents=True, exist_ok=True)
    max_item = pl.scan_parquet("data/processed/train.parquet").select(
        pl.col("track_id").max()
    ).collect().item()
    if max_item is None or max_item < K + 1:
        raise SystemExit("Train catalog must contain at least ten recommendable tracks")
    num_items = max_item + 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; catalog: {num_items - 2} tracks", flush=True)

    def make_loader(split, generator=None):
        dataset = SequentialDataset(
            split=split, max_length=MAX_LENGTH, stride=STRIDE,
            sample_fraction=args.train_fraction if split == "train" else 1.0,
            seed=args.seed,
        )
        if not len(dataset):
            raise ValueError(f"No valid windows in {split}")
        sampler = RandomSampler(dataset, generator=generator) if generator is not None else None
        return DataLoader(dataset, sampler=sampler, batch_size=args.batch_size,
                          num_workers=args.workers, pin_memory=device.type == "cuda",
                          persistent_workers=args.workers > 0)

    if args.test_only:
        evaluate_test(args, out, num_items, device, make_loader, evaluate)
    else:
        optimize(args, out, num_items, device, make_loader, train_epoch, evaluate)


if __name__ == "__main__":
    main()
