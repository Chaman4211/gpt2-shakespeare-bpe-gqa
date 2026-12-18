import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupedQueryAttention(nn.Module):
    """
    Custom causal Grouped Query Attention.

    Multiple Query heads share fewer Key and Value heads.
    """

    def __init__(
        self,
        embed_dim=256,
        num_query_heads=8,
        num_kv_heads=2,
        dropout=0.1
    ):
        super().__init__()

        if embed_dim % num_query_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by query heads."
            )

        if num_query_heads % num_kv_heads != 0:
            raise ValueError(
                "Query heads must be divisible by KV heads."
            )

        self.embed_dim = embed_dim
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads

        self.head_dim = embed_dim // num_query_heads
        self.groups = num_query_heads // num_kv_heads

        # Separate Query, Key and Value projections.
        self.q_proj = nn.Linear(
            embed_dim, num_query_heads * self.head_dim
        )

        self.k_proj = nn.Linear(
            embed_dim, num_kv_heads * self.head_dim
        )

        self.v_proj = nn.Linear(
            embed_dim, num_kv_heads * self.head_dim
        )

        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.attention_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, seq_length, _ = x.shape

        # Project input into Query, Key and Value.
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape into attention heads.
        q = q.view(
            batch_size,
            seq_length,
            self.num_query_heads,
            self.head_dim
        )

        k = k.view(
            batch_size,
            seq_length,
            self.num_kv_heads,
            self.head_dim
        )

        v = v.view(
            batch_size,
            seq_length,
            self.num_kv_heads,
            self.head_dim
        )

        # Move head dimension before sequence dimension.
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Share each KV head across its group of Query heads.
        k = k.repeat_interleave(self.groups, dim=1)
        v = v.repeat_interleave(self.groups, dim=1)

        # Calculate scaled dot-product attention.
        scores = torch.matmul(
            q, k.transpose(-2, -1)
        ) / (self.head_dim ** 0.5)

        # Causal mask: prevent looking at future tokens.
        causal_mask = torch.tril(
            torch.ones(
                seq_length,
                seq_length,
                device=x.device,
                dtype=torch.bool
            )
        )

        scores = scores.masked_fill(
            ~causal_mask,
            torch.finfo(scores.dtype).min
        )

        attention_weights = F.softmax(scores, dim=-1)

        attention_weights = self.attention_dropout(
            attention_weights
        )

        # Combine attention weights with Values.
        output = torch.matmul(attention_weights, v)

        # Combine all Query heads.
        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size,
            seq_length,
            self.embed_dim
        )

        # Final output projection.
        output = self.out_proj(output)

        return self.residual_dropout(output)
