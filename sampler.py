import torch


def sample_negatives(
    positive_ids,
    num_items,
    n_negatives=1,
):
    negatives = torch.randint(
        low=2,
        high=num_items - 1,
        size=(positive_ids.shape[0], n_negatives),
        device=positive_ids.device,
    )

    negatives += (
        negatives >= positive_ids.unsqueeze(1)
    ).long()

    return negatives