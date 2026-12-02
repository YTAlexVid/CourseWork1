import torch

def hit_rate_at_k(
        reccomendations: torch.Tensor,
        targets: torch.Tensor,
        k: int = 10
) -> torch.Tensor:
    reccomendations = reccomendations[:, :k]
    hits = reccomendations == targets.unsqueeze(1)
    return hits.any(dim=1).float()

def ndcg_at_k(
        reccomendations: torch.Tensor,
        targets: torch.Tensor,
        k: int = 10
) -> torch.Tensor:
    reccomendations = reccomendations[:, :k]
    hits = reccomendations == targets.unsqueeze(1)
    ranks = torch.arange(
        1,
        reccomendations.shape[1] + 1,
        device=reccomendations.device,
        dtype=torch.float32
    )

    discounts = 1 / torch.log2(ranks + 1)
    return (hits * discounts).sum(dim=1)