import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from statistics import mean, stdev

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, RandomSampler, Sampler, Subset


ORDER = {"A": (True, True), "B": (False, True),
         "C": (True, False), "D": (False, False)}


class PrefixDataset(Dataset):

    def __init__(self, windows, days):
        self.windows = windows
        self.cutoff = days * 86_400
        self.offsets = []
        counts = []
        for user, start, end, loss_start in windows.indices:
            eligible = windows.histories[user][2]
            offsets = np.flatnonzero(eligible[loss_start:end]) + loss_start - start
            self.offsets.append(offsets.astype(np.uint16))
            counts.append(len(offsets))
        self.ends = np.cumsum(counts, dtype=np.int64)

    def __len__(self):
        return int(self.ends[-1]) if len(self.ends) else 0

    def __getitem__(self, index):
        window = int(self.ends.searchsorted(index, side="right"))
        previous = int(self.ends[window - 1]) if window else 0
        user, start, _, _ = self.windows.indices[window]
        position = int(start) + int(self.offsets[window][index - previous])
        tracks, timestamps, _ = self.windows.histories[user]
        prefix = tracks[start:position + 1]
        age = timestamps[position] - timestamps[start:position + 1]
        return prefix, age < self.cutoff, int(tracks[position + 1])

    def with_min_group_events(self, minimum):
        selected = []
        previous = 0
        for (user, start, end, _), offsets in zip(self.windows.indices, self.offsets):
            times = self.windows.histories[user][1][start:end]
            old = times.searchsorted(times[offsets] - self.cutoff, side="right")
            recent = offsets.astype(np.int64) + 1 - old
            selected.extend(previous + np.flatnonzero((old >= minimum) & (recent >= minimum)))
            previous += len(offsets)
        return Subset(self, selected)


def collate(examples):
    width = max(len(prefix) for prefix, _, _ in examples)
    items = np.zeros((len(examples), width), dtype=np.int64)
    recent = np.zeros_like(items, dtype=bool)
    targets = np.empty(len(examples), dtype=np.int64)
    for row, (prefix, group, target) in enumerate(examples):
        items[row, :len(prefix)] = prefix
        recent[row, :len(prefix)] = group
        targets[row] = target
    return tuple(map(torch.from_numpy, (items, recent, targets)))


class OrderSASRec(nn.Module):
    def __init__(self, catalog_size, max_length, dimension, blocks, dropout, variant):
        super().__init__()
        self.catalog_size = catalog_size
        self.dimension = dimension
        self.old_order, self.recent_order = ORDER[variant]
        self.items = nn.Embedding(catalog_size, dimension, padding_idx=0)
        self.groups = nn.Embedding(2, dimension)
        self.positions = nn.Embedding(max_length, dimension)
        self.prediction = nn.Parameter(torch.empty(1, 1, dimension))
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=dimension, nhead=1, dim_feedforward=dimension,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=blocks, norm=nn.LayerNorm(dimension),
            enable_nested_tensor=False,
        )
        for parameter in (self.items.weight, self.groups.weight,
                          self.positions.weight, self.prediction):
            nn.init.normal_(parameter, std=0.02)
        with torch.no_grad():
            self.items.weight[0].zero_()

    def forward(self, items, recent):
        valid = items.ne(0)
        old = valid & ~recent
        recent = valid & recent
        positions = torch.where(recent, recent.long().cumsum(1), old.long().cumsum(1))
        ordered = (old & self.old_order) | (recent & self.recent_order)
        hidden = self.items(items) * math.sqrt(self.dimension)
        hidden = hidden + self.groups(recent.long())
        hidden = hidden + self.positions((positions - 1).clamp_min(0)) * ordered.unsqueeze(-1)
        prediction = self.prediction.expand(items.shape[0], -1, -1)
        hidden = self.dropout(torch.cat((hidden, prediction), dim=1))
        padding = F.pad(~valid, (0, 1), value=False)
        return self.encoder(hidden, src_key_padding_mask=padding)[:, -1]


def log_progress(label, batch, total_batches, started, device):
    if batch != 1 and batch != total_batches and batch % 20:
        return
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - started
    remaining = (total_batches - batch) * elapsed / batch
    print(f"{label}: {batch:,}/{total_batches:,} batches | "
          f"{elapsed:.1f}s elapsed | ~{remaining / 60:.1f} min left", flush=True)


def training_epoch(model, forward, loader, optimizer, device, negatives, sample_negatives):
    model.train()
    total = torch.zeros((), device=device)
    count = 0
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    started = perf_counter()
    for batch, (items, recent, targets) in enumerate(loader, 1):
        items, recent, targets = (x.to(device, non_blocking=True) for x in (items, recent, targets))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            hidden = forward(items, recent)
            positives = (hidden * model.items(targets)).sum(-1)
            ids = sample_negatives(targets, model.catalog_size, n_negatives=negatives)
            scores = torch.bmm(model.items(ids), hidden.unsqueeze(-1)).squeeze(-1)
            loss = F.softplus(-positives.float()).mean() + F.softplus(scores.float()).mean()
        loss.backward()
        optimizer.step()
        total += loss.detach() * targets.numel()
        count += targets.numel()
        log_progress("Train", batch, len(loader), started, device)
    return total.item() / count


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    count = 0
    started = perf_counter()
    for batch, (items, recent, targets) in enumerate(loader, 1):
        items, recent, targets = (x.to(device, non_blocking=True) for x in (items, recent, targets))
        scores = model(items, recent) @ model.items.weight.T
        scores[:, :2] = -torch.inf
        hits = scores.topk(10).indices.eq(targets[:, None])
        discounts = torch.arange(2, 12, device=device).log2().reciprocal()
        totals[0] += hits.any(1).sum()
        totals[1] += (hits * discounts).sum(dtype=torch.float64)
        count += targets.numel()
        log_progress("Evaluation", batch, len(loader), started, device)
    hr, ndcg = (totals / count).tolist()
    return {"hr@10": hr, "ndcg@10": ndcg, "targets": count}


def check_permutations():
    torch.manual_seed(42)
    items = torch.tensor([[2, 3, 5, 6, 8, 0], [3, 3, 4, 8, 0, 0]])
    recent = torch.tensor([[0, 0, 1, 1, 1, 0], [0, 0, 1, 1, 0, 0]], dtype=torch.bool)
    old_swap = items[:, [1, 0, 2, 3, 4, 5]]
    recent_swap = items[:, [0, 1, 3, 2, 4, 5]]
    with torch.inference_mode():
        for variant, (old_order, recent_order) in ORDER.items():
            model = OrderSASRec(16, 8, 16, 2, 0.1, variant).eval()
            baseline = model(items, recent) @ model.items.weight.T
            for enabled, swapped in ((old_order, old_swap), (recent_order, recent_swap)):
                scores = model(swapped, recent) @ model.items.weight.T
                if enabled:
                    assert not torch.allclose(scores[0], baseline[0])
                else:
                    torch.testing.assert_close(scores, baseline, atol=1e-6, rtol=1e-5)
    print("A–D permutation checks passed.")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class EpochSamples(Sampler):

    def __init__(self, dataset, size):
        self.total = len(dataset)
        self.size = min(size, self.total)
        self.epoch = 1
        self.cycle = -1
        self.indices = None

    def __len__(self):
        return min(self.size, self.total - ((self.epoch - 1) % self.epochs_per_cycle) * self.size)

    @property
    def epochs_per_cycle(self):
        return (self.total + self.size - 1) // self.size

    def __iter__(self):
        cycle, offset = divmod(self.epoch - 1, self.epochs_per_cycle)
        if cycle != self.cycle:
            self.indices = np.random.default_rng(42 + cycle).permutation(self.total)
            self.cycle = cycle
        start = offset * self.size
        return iter(self.indices[start:start + self.size].tolist())


def make_loader(dataset, args, device, shuffle=False, seed=42):
    if not len(dataset):
        raise ValueError("No eligible targets in this split")
    sampler = None
    if shuffle:
        sampler = (EpochSamples(dataset, args.train_limit) if args.rotate_train
                   else RandomSampler(dataset, generator=torch.Generator()))
    return DataLoader(
        dataset, batch_size=args.batch_size, sampler=sampler,
        generator=torch.Generator().manual_seed(seed),
        num_workers=args.workers, persistent_workers=args.workers > 0,
        pin_memory=device.type == "cuda", collate_fn=collate,
    )


def sample_subset(dataset, limit, seed):
    if limit is None or limit >= len(dataset):
        return dataset
    indices = np.random.default_rng(seed).choice(len(dataset), limit, replace=False)
    return Subset(dataset, np.sort(indices))


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def save_weights(path, weights):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        torch.save(weights, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description='Train and evaluate the four Old/Recent SASRec order ablations.')
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("results/order_ablation"))
    parser.add_argument("--days", nargs="+", type=float, default=[1, 3, 7])
    parser.add_argument("--variants", nargs="+", choices=ORDER, default=list(ORDER))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--rotate-train", action="store_true")
    parser.add_argument("--compile-mode", choices=("eager", "default", "reduce-overhead"),
                        default="eager", help="Compilation mode for the training forward pass")
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--min-group-events", type=int, default=0,
                        help="Test only on prefixes with at least this many events in each group")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        check_permutations()
        return
    if any(not math.isfinite(day) or day <= 0 for day in args.days) or args.workers < 0:
        parser.error("--days must be positive and --workers non-negative")
    if args.min_group_events < 0 or (args.min_group_events and not args.test_only):
        parser.error("--min-group-events is non-negative and requires --test-only")
    args.test_suffix = f"_min{args.min_group_events}_each" if args.min_group_events else ""
    if args.rotate_train and args.train_limit is None:
        parser.error("--rotate-train requires --train-limit")
    for value in (args.epochs, args.patience, args.batch_size,
                  args.train_limit, args.validation_limit):
        if value is not None and value < 1:
            parser.error("epoch, patience, batch and sample limits must be positive")

    project = args.project.resolve()
    os.chdir(project)
    sys.path.insert(0, str(project))
    import polars as pl
    from datasets import SequentialDataset
    from sampler import sample_negatives

    source = json.loads(Path("results/sasrec_refine/best_config.json").read_text())
    catalog = pl.scan_parquet("data/processed/train.parquet").select(
        pl.col("track_id").max()
    ).collect().item() + 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; cutoffs: {args.days}; seeds: {args.seeds}", flush=True)
    reports = []
    for days in args.days:
        report = run_threshold(args, days, source, catalog, device,
                               SequentialDataset, sample_negatives)
        if report is not None:
            reports.append(report)
    if args.test_only:
        save_json(args.output.resolve() / f"test_summary{args.test_suffix}.json", reports)


def run_threshold(args, days, source, catalog, device,
                  SequentialDataset, sample_negatives):
    params = source["params"]
    fixed = source["fixed_params"]
    length, stride = fixed["max_length"], fixed["stride"]
    print(f"Old cutoff: {days:g} days", flush=True)

    def split(name):
        windows = SequentialDataset(split=name, max_length=length, stride=stride)
        return PrefixDataset(windows, days)

    directory = args.output.resolve() / f"tau_{days:g}d"
    directory.mkdir(parents=True, exist_ok=True)
    jobs = [(variant, seed, directory / f"{variant}_seed{seed}")
            for seed in args.seeds for variant in args.variants]
    architecture = dict(catalog_size=catalog, max_length=length,
                        dimension=params["embedding_dim"], blocks=params["num_blocks"],
                        dropout=params["dropout"])

    if args.test_only:
        for _, _, path in jobs:
            if not path.with_suffix(".pt").is_file() or not path.with_suffix(".json").is_file():
                raise SystemExit(f"Missing completed training artifacts: {path}")
        test = split("test")
        total_targets = len(test)
        if args.min_group_events:
            test = test.with_min_group_events(args.min_group_events)
        if not len(test):
            raise SystemExit(f"No test targets satisfy the filter for cutoff {days:g} days")
        print(f"Test targets: {len(test):,}/{total_targets:,}; "
              f"minimum per group: {args.min_group_events}", flush=True)
        test_loader = make_loader(test, args, device)
        results = []
        for variant, seed, path in jobs:
            record = json.loads(path.with_suffix(".json").read_text())
            model = OrderSASRec(**record["architecture"], variant=variant).to(device)
            model.load_state_dict(torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True))
            result = {"variant": variant, "seed": seed, **evaluate(model, test_loader, device)}
            save_json(path.with_suffix(f".test{args.test_suffix}.json"), result)
            results.append(result)
            print(json.dumps(result), flush=True)
            del model
        contrasts = []
        for seed in args.seeds:
            values = {row["variant"]: row["ndcg@10"]
                      for row in results if row["seed"] == seed}
            if set(values) == set(ORDER):
                a, b, c, d = (values[variant] for variant in ORDER)
                contrasts.append({
                    "seed": seed,
                    "recent_order": ((a - c) + (b - d)) / 2,
                    "old_order": ((a - b) + (c - d)) / 2,
                    "interaction": a - b - c + d,
                })
        summary = {}
        for variant in args.variants:
            rows = [row for row in results if row["variant"] == variant]
            summary[variant] = {}
            for metric in ("hr@10", "ndcg@10"):
                values = [row[metric] for row in rows]
                summary[variant][metric] = {
                    "mean": mean(values), "std": stdev(values) if len(values) > 1 else None,
                }
        report = {
            "days": days, "min_group_events": args.min_group_events,
            "test_targets": len(test), "total_test_targets": total_targets,
            "results": results, "summary": summary, "contrasts": contrasts,
        }
        save_json(directory / f"test_results{args.test_suffix}.json", report)
        return report

    settings = {
        "days": days, "architecture": architecture, "source_params": params,
        "source_trial": source.get("trial"), "train_limit": args.train_limit,
        "validation_limit": args.validation_limit, "batch_size": args.batch_size,
        "max_epochs": args.epochs, "patience": args.patience,
        "stride": stride, "val_every": fixed["val_every"],
    }
    manifest = directory / "settings.json"
    if args.rotate_train:
        settings["rotate_train"] = True
    if args.compile_mode != "eager":
        settings["compile_mode"] = args.compile_mode
    if manifest.exists():
        if json.loads(manifest.read_text()) != settings:
            raise ValueError(f"{directory}: settings changed; choose another --output")
    else:
        if any(directory.glob("*.pt")):
            raise ValueError(f"{directory}: checkpoints predate the run settings; choose another --output")
        save_json(manifest, settings)

    remaining = [(variant, seed, path) for variant, seed, path in jobs
                 if not (path.with_suffix(".pt").is_file() and path.with_suffix(".json").is_file())]
    if not remaining:
        print(f"{directory}: all requested trainings already complete.", flush=True)
        return
    training = split("train")
    if not args.rotate_train:
        training = sample_subset(training, args.train_limit, 42)
    validation = sample_subset(split("validation"), args.validation_limit, 42)
    validation_loader = make_loader(validation, args, device)
    train_per_epoch = min(len(training), args.train_limit) if args.rotate_train else len(training)
    print(f"Train targets per epoch: up to {train_per_epoch:,}; "
          f"validation targets: {len(validation):,}", flush=True)
    for variant, seed, path in remaining:
        train_run(variant, seed, path, settings, training, validation_loader,
                  args, device, sample_negatives)


def train_run(variant, seed, path, settings, training, validation_loader,
              args, device, sample_negatives):
    seed_everything(seed)
    params = settings["source_params"]
    loader = make_loader(training, args, device, shuffle=True, seed=seed)
    model = OrderSASRec(**settings["architecture"], variant=variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"],
                                  weight_decay=params["weight_decay"])
    progress = path.with_suffix(".resume.pt")
    history = []
    best = -math.inf
    best_epoch = 0
    best_weights = None
    stale = 0
    epoch = 0
    if progress.is_file():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        best = saved["best"]
        best_epoch = saved["best_epoch"]
        best_weights = saved["best_weights"]
        stale = saved["stale"]
        epoch = saved["epoch"]
        del saved
        print(f"{variant} seed {seed}: resuming after epoch {epoch}", flush=True)

    forward = model.forward
    if args.compile_mode != "eager":
        forward = torch.compile(forward, mode=args.compile_mode)
    print(f"{variant} seed {seed}: training forward mode={args.compile_mode}", flush=True)

    while epoch < args.epochs and stale < args.patience:
        epoch += 1
        epoch_seed = (seed + epoch * 1_000_003) % (2 ** 32)
        seed_everything(epoch_seed)
        if args.rotate_train:
            loader.sampler.epoch = epoch
        else:
            loader.sampler.generator.manual_seed(epoch_seed)
        print(f"{variant} seed {seed} epoch {epoch}/{args.epochs} starting", flush=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        loss = training_epoch(model, forward, loader, optimizer, device, params["n_negatives"],
                              sample_negatives)
        train_seconds = perf_counter() - started
        if not math.isfinite(loss):
            raise ValueError(f"{variant} seed {seed}: non-finite loss at epoch {epoch}")
        row = {"epoch": epoch, "train_loss": loss, "train_seconds": train_seconds}
        if device.type == "cuda":
            row["gpu_peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
            row["gpu_peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
        if epoch % settings["val_every"] == 0 or epoch == args.epochs:
            started = perf_counter()
            row.update(evaluate(model, validation_loader, device))
            row["validation_seconds"] = perf_counter() - started
            if row["ndcg@10"] > best:
                best = row["ndcg@10"]
                best_epoch = epoch
                best_weights = {key: value.detach().to("cpu", copy=True)
                                for key, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
        history.append(row)
        save_weights(progress, {
            "epoch": epoch, "history": history, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "best": best,
            "best_epoch": best_epoch, "best_weights": best_weights, "stale": stale,
        })
        print(json.dumps({"days": settings["days"], "variant": variant, "seed": seed, **row}),
              flush=True)

    save_weights(path.with_suffix(".pt"), best_weights)
    save_json(path.with_suffix(".json"), {
        **settings, "variant": variant, "seed": seed, "best_epoch": best_epoch,
        "best_ndcg": best, "history": history,
    })
    progress.unlink()


if __name__ == "__main__":
    main()
