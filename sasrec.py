import torch
import torch.nn as nn

class SASRecBlock(nn.Module):
    def __init__(
            self,
            embedding_dim: int,
            num_heads: int,
            dropout: float
    ):
        super().__init__()

        self.attention_norm = nn.LayerNorm(embedding_dim)
        self.ffn_norm = nn.LayerNorm(embedding_dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, causal_mask, padding_mask):
        normalized = self.attention_norm(x)
        attention_output, _ = self.attention(
            query=normalized,
            key=normalized,
            value=normalized,
            attn_mask=causal_mask,
            key_padding_mask=padding_mask,
            need_weights=False
        )

        x = x + self.dropout(attention_output)

        x = x + self.dropout(self.ffn(self.ffn_norm(x)))

        x = x.masked_fill(
            padding_mask.unsqueeze(-1), 0.0
        )

        return x

class SASRec(nn.Module):
    def __init__(
            self,
            num_items: int,
            max_length: int = 256,
            embedding_dim: int = 64,
            num_heads: int = 1,
            num_blocks: int = 2,
            dropout: float = 0.2
    ):
        super().__init__()

        self.num_items = num_items
        self.max_length = max_length
        self.embedding_dim = embedding_dim

        self.item_embedding = nn.Embedding(
            num_items,
            embedding_dim,
            padding_idx=0
        )

        self.position_embedding = nn.Embedding(
            max_length,
            embedding_dim
        )

        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            SASRecBlock(embedding_dim, num_heads, dropout) for _ in range(num_blocks)
        ])

        self.final_norm = nn.LayerNorm(embedding_dim)

        self.register_buffer(
            "causal_mask",
            torch.ones(
                max_length,
                max_length,
                dtype=torch.bool
            ).triu(diagonal=1),
            persistent=False
        )

        nn.init.normal_(
            self.item_embedding.weight, std=0.02
        )

        nn.init.normal_(
            self.position_embedding.weight, std=0.02
        )

        with torch.no_grad():
            self.item_embedding.weight[0].zero_()


    def forward(self, sequence, attention_mask):
        length = sequence.shape[1]

        if length > self.max_length:
            raise ValueError("Sequence is too long")

        positions = torch.arange(
            length, device=sequence.device
        )

        x = (
            self.item_embedding(sequence) * self.embedding_dim ** 0.5
        )

        x = x + self.position_embedding(positions)
        x = self.dropout(x)

        padding_mask = ~attention_mask
        causal_mask = self.causal_mask[:length, :length]

        x = x.masked_fill(
            padding_mask.unsqueeze(-1), 0.0
        )

        for block in self.blocks:
            x = block(x, causal_mask, padding_mask)

        x = self.final_norm(x)

        x = x.masked_fill(
            padding_mask.unsqueeze(-1), 0.0
        )

        return x

    def score_items(self, hidden_states, item_ids):
        embeddings = self.item_embedding(item_ids)

        if item_ids.ndim == 1:
            return (hidden_states * embeddings).sum(dim=-1)

        return torch.bmm(
            embeddings,
            hidden_states.unsqueeze(-1),
        ).squeeze(-1)

    def score_all(self, hidden_states):
        scores = hidden_states @ self.item_embedding.weight.T

        scores[..., :2] = -torch.inf

        return scores