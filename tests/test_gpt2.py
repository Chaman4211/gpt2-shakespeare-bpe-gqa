import pytest
import torch

from gpt2 import GPT2LanguageModel


def make_model():
    return GPT2LanguageModel(
        vocab_size=512,
        block_size=16,
        n_layer=2,
        embed_dim=32,
        num_query_heads=4,
        num_kv_heads=2,
        dropout=0.0,
    )


def test_forward_shapes_and_loss():
    model = make_model()
    inputs = torch.randint(0, 512, (2, 10))
    targets = torch.randint(0, 512, (2, 10))
    logits, loss = model(inputs, targets)

    assert logits.shape == (2, 10, 512)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_backward_pass():
    model = make_model()
    inputs = torch.randint(0, 512, (2, 10))
    targets = torch.randint(0, 512, (2, 10))
    _, loss = model(inputs, targets)
    loss.backward()

    missing = [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is None
    ]
    assert not missing, missing


def test_weight_tying():
    model = make_model()
    assert (
        model.token_embedding.weight.data_ptr()
        == model.lm_head.weight.data_ptr()
    )


def test_generation():
    model = make_model()
    prompt = torch.zeros((1, 3), dtype=torch.long)
    result = model.generate(prompt, max_new_tokens=5, top_k=10)
    assert result.shape == (1, 8)


def test_generation_restores_training_mode():
    model = make_model().train()
    model.generate(torch.zeros((1, 2), dtype=torch.long), max_new_tokens=1)
    assert model.training


def test_sequence_limit():
    model = make_model()
    with pytest.raises(ValueError, match="exceeds block size"):
        model(torch.randint(0, 512, (1, 17)))


def test_invalid_temperature():
    model = make_model()
    with pytest.raises(ValueError, match="Temperature must be greater"):
        model.generate(torch.zeros((1, 2), dtype=torch.long), temperature=0)
