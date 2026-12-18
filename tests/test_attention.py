import pytest
import torch

from attention import GroupedQueryAttention


def make_attention():
    return GroupedQueryAttention(32, 4, 2, dropout=0.0)


def test_output_shape():
    output = make_attention()(torch.randn(2, 12, 32))
    assert output.shape == (2, 12, 32)


def test_causal_masking():
    torch.manual_seed(42)
    model = make_attention().eval()
    original = torch.randn(2, 12, 32)
    modified = original.clone()
    modified[:, 6:] += 10

    with torch.no_grad():
        first = model(original)
        second = model(modified)

    assert torch.allclose(first[:, :6], second[:, :6], atol=1e-6)


def test_gradient_flow():
    model = make_attention()
    inputs = torch.randn(2, 8, 32, requires_grad=True)
    model(inputs).square().mean().backward()

    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize(
    "embed_dim,query_heads,kv_heads",
    [(30, 4, 2), (32, 3, 2), (32, 4, 0)],
)
def test_invalid_head_configuration(embed_dim, query_heads, kv_heads):
    with pytest.raises((ValueError, ZeroDivisionError)):
        GroupedQueryAttention(embed_dim, query_heads, kv_heads)
