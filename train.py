import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from tqdm.auto import tqdm

from metrics import hit_rate_at_k, ndcg_at_k
from sampler import sample_negatives

def train_epoch(
    model,
    loader,
    optimizer,
    device,
    use_amp=True,
    n_negatives=1,
):
    model.train()

    amp_enabled = (
        use_amp
        and device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    total_loss = torch.zeros((), device=device)
    num_predictions = 0

    for batch in tqdm(
        loader,
        desc="Training",
        leave=False,
    ):
        sequence = batch["sequence"].to(
            device, non_blocking=True
        )
        targets = batch["targets"].to(
            device, non_blocking=True
        )
        attention_mask = batch["attention_mask"].to(
            device, non_blocking=True
        )
        loss_mask = batch["loss_mask"].to(
            device, non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=amp_enabled,
        ):
            hidden_states = model(
                sequence, attention_mask
            )

            hidden = hidden_states[loss_mask]
            positive_ids = targets[loss_mask]

            if positive_ids.numel() == 0:
                continue

            negative_ids = sample_negatives(
                positive_ids,
                model.num_items,
                n_negatives=n_negatives,
            )

            pos_logits = model.score_items(
                hidden, positive_ids
            )

            neg_logits = model.score_items(
                hidden, negative_ids
            )

            pos_loss = F.softplus(
                -pos_logits.float()
            ).mean()

            neg_loss = F.softplus(
                neg_logits.float()
            ).mean()

            loss = pos_loss + neg_loss

        loss.backward()
        optimizer.step()

        n = positive_ids.numel()
        total_loss += loss.detach() * n
        num_predictions += n

    if num_predictions == 0:
        raise ValueError("No training predictions")

    return total_loss.item() / num_predictions

@torch.inference_mode()
def evaluate(model, loader, device, k=10, chunk_size=256):
    model.eval()

    total_hr = torch.zeros((), device=device)
    total_ndcg = torch.zeros((), device=device)

    num_predictions = 0

    for batch in tqdm(loader, desc='Evaluation', leave=False):
        sequence = batch['sequence'].to(device, non_blocking=True)
        targets = batch['targets'].to(device, non_blocking=True)
        attention_mask = batch['attention_mask'].to(device, non_blocking=True)
        loss_mask = batch['loss_mask'].to(device, non_blocking=True)

        hidden_states = model(sequence, attention_mask)

        hidden = hidden_states[loss_mask]
        positive_ids = targets[loss_mask]

        for start in range(0, len(hidden), chunk_size):
            end = start + chunk_size

            hidden_chunk = hidden[start:end]
            targets_chunk = positive_ids[start:end]

            scores = model.score_all(hidden_chunk)

            recommendations = scores.topk(k, dim=-1).indices

            hr = hit_rate_at_k(recommendations, targets_chunk, k)

            ndcg = ndcg_at_k(recommendations, targets_chunk, k)

            total_hr += hr.sum()
            total_ndcg += ndcg.sum()

            num_predictions += len(targets_chunk)

    if num_predictions == 0:
        raise ValueError('No valid evaluation predictions')

    return {
        f'hr@{k}': total_hr.item() / num_predictions,
        f'ndcg@{k}': total_ndcg.item() / num_predictions
    }


def train(
        model,
        train_loader,
        val_loader,
        device,
        learning_rate=0.001,
        max_epochs=30,
        patience=3,
        k=10,
        chunk_size=4096,
        checkpoint_path='checkpoints/sasrec.pt',
        log_path='results/sasrec.csv'
):
        model.to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.001,
            weight_decay=0.01,
            fused=True
        )

        checkpoint_path = Path(checkpoint_path)
        log_path = Path(log_path)

        checkpoint_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        log_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        best_ndcg = -float('inf')
        best_epoch = 0
        epochs_without_improvement = 0

        history = []

        for epoch in range(1, max_epochs + 1):
            start_time = time.perf_counter()

            train_loss = train_epoch(
                model,
                train_loader,
                optimizer,
                device
            )

            train_time = time.perf_counter() - start_time

            val_start_time = time.perf_counter()

            metrics = evaluate(
                model,
                val_loader,
                device,
                k,
                chunk_size
            )

            val_time = time.perf_counter() - val_start_time

            hr = metrics[f'hr@{k}']
            ndcg = metrics[f'ndcg@{k}']

            row = {
                'epoch': epoch,
                'train_loss': train_loss,
                f'hr@{k}': hr,
                f'ndcg@{k}': ndcg,
                'train_time': train_time,
                'val_time': val_time
            }

            history.append(row)

            tqdm.write(
                f'Epoch {epoch}/{max_epochs} | '
                f'Loss: {train_loss:.4f} | '
                f'HR@{k}: {hr:.4f} | '
                f'NDCG@{k}: {ndcg:.4f} | '
                f'Train: {train_time:.1f}s | '
                f'Val: {val_time:.1f}s'
            )

            with log_path.open('w', newline='') as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=row.keys()
                )

                writer.writeheader()
                writer.writerows(history)

            if ndcg > best_ndcg:

                best_ndcg = ndcg
                best_epoch = epoch

                epochs_without_improvement = 0

                torch.save(
                    model.state_dict(),
                    checkpoint_path
                )

                tqdm.write('Best model saved')

            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= patience:
                print(f'Early stopping at epoch {epoch}')
                break

        model.load_state_dict(
            torch.load(
                checkpoint_path,
                map_location=device,
                weights_only=True
            )
        )

        model.eval()

        print(f'Best epoch: {best_epoch}')
        print(f'Best NDCG@{k}: {best_ndcg:.4f}')

        return history