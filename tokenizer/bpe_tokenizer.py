import json
import re
from collections import Counter
from pathlib import Path


class BPETokenizer:
    """Custom byte-level BPE tokenizer."""

    def __init__(self):
        # Preserve whitespace, words and punctuation separately.
        self.pattern = re.compile(r"\w+|[^\w\s]+|\s+", re.UNICODE)
        self.vocab = [bytes([i]) for i in range(256)]
        self.merges = []
        self.trained = False

    def _apply_merge(self, sequence, pair, new_id):
        """Merge non-overlapping occurrences of an adjacent pair."""
        result = []
        i = 0

        while i < len(sequence):
            if (
                i + 1 < len(sequence)
                and sequence[i] == pair[0]
                and sequence[i + 1] == pair[1]
            ):
                result.append(new_id)
                i += 2
            else:
                result.append(sequence[i])
                i += 1

        return tuple(result)

    def train(self, text, vocab_size=512, min_frequency=2):
        """Learn BPE merges from training text."""

        if not text:
            raise ValueError("Training text cannot be empty.")

        if vocab_size < 256:
            raise ValueError("Vocabulary size must be at least 256.")

        self.vocab = [bytes([i]) for i in range(256)]
        self.merges = []

        # Count repeated pre-tokenized pieces to reduce computation.
        piece_counts = Counter(
            match.group().encode("utf-8")
            for match in self.pattern.finditer(text)
        )

        sequences = {
            tuple(piece): count
            for piece, count in piece_counts.items()
        }

        print("Unique text pieces:", len(sequences))
        print("Initial vocabulary:", len(self.vocab))

        total_merges = vocab_size - 256

        for step in range(total_merges):

            pair_counts = Counter()

            # Count adjacent pairs, weighted by their frequency.
            for sequence, frequency in sequences.items():
                for i in range(len(sequence) - 1):
                    pair_counts[
                        (sequence[i], sequence[i + 1])
                    ] += frequency

            if not pair_counts:
                print("No more pairs available.")
                break

            best_pair, frequency = pair_counts.most_common(1)[0]

            if frequency < min_frequency:
                print("Minimum frequency reached.")
                break

            new_id = len(self.vocab)

            merged_bytes = (
                self.vocab[best_pair[0]]
                + self.vocab[best_pair[1]]
            )

            self.vocab.append(merged_bytes)
            self.merges.append(best_pair)

            updated_sequences = Counter()

            for sequence, count in sequences.items():
                updated = self._apply_merge(
                    sequence, best_pair, new_id
                )
                updated_sequences[updated] += count

            sequences = dict(updated_sequences)

            if (step + 1) % 25 == 0:
                print(
                    f"Merge {step + 1}/{total_merges} | "
                    f"Frequency: {frequency} | "
                    f"Vocabulary: {len(self.vocab)}"
                )

        self.trained = True

        print("\nBPE training completed.")
        print("Final vocabulary:", len(self.vocab))
        print("Total learned merges:", len(self.merges))

    def encode(self, text):
        """Convert text into BPE token IDs."""

        if not self.trained:
            raise RuntimeError("Train or load the tokenizer first.")

        token_ids = []

        for match in self.pattern.finditer(text):
            sequence = tuple(match.group().encode("utf-8"))

            for merge_index, pair in enumerate(self.merges):
                new_id = 256 + merge_index
                sequence = self._apply_merge(
                    sequence, pair, new_id
                )

            token_ids.extend(sequence)

        return token_ids

    def decode(self, token_ids):
        """Convert token IDs back into original text."""

        raw_bytes = bytearray()

        for token_id in token_ids:
            if not isinstance(token_id, int):
                raise TypeError("Token IDs must be integers.")

            if token_id < 0 or token_id >= len(self.vocab):
                raise ValueError(f"Invalid token ID: {token_id}")

            raw_bytes.extend(self.vocab[token_id])

        return raw_bytes.decode("utf-8")

    def save(self, path):
        """Save tokenizer vocabulary and merge rules."""

        if not self.trained:
            raise RuntimeError("Tokenizer has not been trained.")

        data = {
            "vocab_size": len(self.vocab),
            "merges": [list(pair) for pair in self.merges]
        }

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)

        print("Tokenizer saved:", path)

    def load(self, path):
        """Load a previously trained tokenizer."""

        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        self.vocab = [bytes([i]) for i in range(256)]
        self.merges = []

        for pair in data["merges"]:
            pair = tuple(pair)

            if len(pair) != 2:
                raise ValueError("Invalid BPE merge rule.")

            if any(token < 0 or token >= len(self.vocab)
                   for token in pair):
                raise ValueError("Invalid token in BPE merge rule.")

            merged_bytes = (
                self.vocab[pair[0]] + self.vocab[pair[1]]
            )

            self.merges.append(pair)
            self.vocab.append(merged_bytes)

        if len(self.vocab) != data["vocab_size"]:
            raise ValueError("Tokenizer vocabulary size mismatch.")

        self.trained = True
        print("Tokenizer loaded:", path)
        print("Vocabulary size:", len(self.vocab))
