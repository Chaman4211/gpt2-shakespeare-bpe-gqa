import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer_block import TransformerBlock


class GPT2LanguageModel(nn.Module):
    """
    GPT-2-style decoder-only language model
    using custom Grouped Query Attention.
    """

    def __init__(
        self,
        vocab_size=512,
        block_size=256,
        n_layer=4,
        embed_dim=256,
        num_query_heads=8,
        num_kv_heads=2,
        dropout=0.1,
    ):
        super().__init__()

        self.block_size = block_size

        # Token and positional embeddings
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(block_size, embed_dim)

        self.embedding_dropout = nn.Dropout(dropout)

        # Stack of Transformer Blocks
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    embed_dim=embed_dim,
                    num_query_heads=num_query_heads,
                    num_kv_heads=num_kv_heads,
                    dropout=dropout,
                )
                for _ in range(n_layer)
            ]
        )

        # Final normalization and language-model head
        self.final_layer_norm = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

        # GPT-2-style weight tying
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._initialize_weights)

        # Scale residual projection weights
        for name, parameter in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("network.2.weight"):
                nn.init.normal_(
                    parameter,
                    mean=0.0,
                    std=0.02 / (2 * n_layer) ** 0.5,
                )

    def _initialize_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, targets=None):
        batch_size, seq_length = input_ids.shape

        if seq_length > self.block_size:
            raise ValueError(
                f"Sequence length {seq_length} exceeds "
                f"block size {self.block_size}."
            )

        positions = torch.arange(
            seq_length,
            device=input_ids.device,
        )

        token_embeddings = self.token_embedding(input_ids)
        position_embeddings = self.position_embedding(positions)

        x = token_embeddings + position_embeddings
        x = self.embedding_dropout(x)

        x = self.blocks(x)
        x = self.final_layer_norm(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        max_new_tokens=100,
        temperature=1.0,
        top_k=None,
    ):
        if temperature <= 0:
            raise ValueError("Temperature must be greater than zero.")

        was_training = self.training
        self.eval()

        try:
            for _ in range(max_new_tokens):

                # Keep only the most recent context tokens
                input_context = input_ids[:, -self.block_size:]

                logits, _ = self(input_context)

                # Get predictions for the final position
                logits = logits[:, -1, :] / temperature

                # Optional top-k sampling
                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    values, _ = torch.topk(logits, k)
                    threshold = values[:, [-1]]
                    logits[logits < threshold] = float("-inf")

                probabilities = F.softmax(logits, dim=-1)

                next_token = torch.multinomial(
                    probabilities,
                    num_samples=1,
                )

                input_ids = torch.cat(
                    (input_ids, next_token),
                    dim=1,
                )

        finally:
            self.train(was_training)

        return input_ids


if __name__ == "__main__":
    print("GPT-2 model module loaded successfully.")
