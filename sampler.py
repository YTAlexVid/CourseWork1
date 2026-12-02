import torch


def sample_negatives(
        positive_ids: torch.Tensor,
        num_items: int
) -> torch.Tensor:
    negatives = torch.randint(
        low=2,
        high=num_items - 1,
        size=positive_ids.shape,
        device=positive_ids.device
    )

    negatives += (negatives >= positive_ids).long()

    return negatives
