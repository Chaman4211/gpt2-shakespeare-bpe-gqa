import torch
import torch.nn as nn

from attention import GroupedQueryAttention


class FeedForward(nn.Module):
    """
    GPT-2-style feed-forward network.
    Expands the embedding dimension by 4x,
    applies GELU, then projects back.
    """

    def __init__(self, embed_dim=256, dropout=0.1):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):
    """
    GPT-2-style pre-LayerNorm Transformer Block
    with custom Grouped Query Attention.
    """

    def __init__(
        self,
        embed_dim=256,
        num_query_heads=8,
        num_kv_heads=2,
        dropout=0.1,
    ):
        super().__init__()

        self.ln1 = nn.LayerNorm(embed_dim)
        self.attention = GroupedQueryAttention(
            embed_dim=embed_dim,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            dropout=dropout,
        )

        self.ln2 = nn.LayerNorm(embed_dim)
        self.feed_forward = FeedForward(
            embed_dim=embed_dim,
            dropout=dropout,
        )

    def forward(self, x):
        # Attention + residual connection
        x = x + self.attention(self.ln1(x))

        # Feed-forward network + residual connection
        x = x + self.feed_forward(self.ln2(x))

        return x
