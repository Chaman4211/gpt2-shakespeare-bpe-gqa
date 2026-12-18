from pathlib import Path

import pytest

from bpe_tokenizer import BPETokenizer


TOKENIZER_PATH = (
    Path(__file__).resolve().parents[1] / "tokenizer" / "bpe_tokenizer.json"
)


@pytest.fixture
def tokenizer():
    instance = BPETokenizer()
    instance.load(TOKENIZER_PATH)
    return instance


def test_saved_tokenizer(tokenizer):
    assert tokenizer.trained
    assert len(tokenizer.vocab) == 512


@pytest.mark.parametrize(
    "sample",
    [
        "To be, or not to be.",
        "Hello! Shakespeare's world.",
        "Unicode: café — 東京",
        "Line one\nLine two\tspaces",
        "",
    ],
)
def test_encode_decode_round_trip(tokenizer, sample):
    assert tokenizer.decode(tokenizer.encode(sample)) == sample


def test_save_and_load(tokenizer, tmp_path):
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)

    loaded = BPETokenizer()
    loaded.load(path)

    sample = "To be, or not to be."
    assert loaded.encode(sample) == tokenizer.encode(sample)
    assert loaded.decode(loaded.encode(sample)) == sample


def test_encode_requires_trained_tokenizer():
    with pytest.raises(RuntimeError, match="Train or load"):
        BPETokenizer().encode("hello")


def test_invalid_training_input():
    tokenizer = BPETokenizer()

    with pytest.raises(ValueError, match="cannot be empty"):
        tokenizer.train("")

    with pytest.raises(ValueError, match="at least 256"):
        tokenizer.train("hello", vocab_size=255)


def test_invalid_token_id(tokenizer):
    with pytest.raises(ValueError, match="Invalid token ID"):
        tokenizer.decode([len(tokenizer.vocab)])
