import torch

from transformer_block import TransformerBlock


def make_block():
    return TransformerBlock(32, 4, 2, dropout=0.0)


def test_output_shape():
    inputs = torch.randn(2, 10, 32)
    assert make_block()(inputs).shape == inputs.shape


def test_gradient_flow():
    block = make_block()
    inputs = torch.randn(2, 10, 32, requires_grad=True)
    block(inputs).square().mean().backward()

    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()

    missing = [
        name for name, parameter in block.named_parameters()
        if parameter.requires_grad and parameter.grad is None
    ]
    assert not missing, missing
