import math

import torch
from torch import nn


class GRU4Rec(nn.Module):

    def __init__(self, num_items, embedding_dim=128, num_layers=1, dropout=0.2):
        super().__init__()
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.item_embedding = nn.Embedding(num_items, embedding_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.GRU(
            input_size=embedding_dim,
            hidden_size=embedding_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.final_norm = nn.LayerNorm(embedding_dim)
        nn.init.normal_(self.item_embedding.weight, std=0.02)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def forward(self, sequence, attention_mask):
        hidden = self.item_embedding(sequence) * math.sqrt(self.embedding_dim)
        hidden, _ = self.encoder(self.dropout(hidden))
        hidden = self.final_norm(self.dropout(hidden))
        return hidden.masked_fill(~attention_mask.unsqueeze(-1), 0.0)

    def score_items(self, hidden_states, item_ids):
        embeddings = self.item_embedding(item_ids)
        if item_ids.ndim == 1:
            return (hidden_states * embeddings).sum(dim=-1)
        return torch.bmm(embeddings, hidden_states.unsqueeze(-1)).squeeze(-1)

    def score_all(self, hidden_states):
        scores = hidden_states @ self.item_embedding.weight.T
        scores[..., :2] = -torch.inf
        return scores
