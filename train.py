import sys
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn

# Make our custom modules available
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tokenizer"))
sys.path.insert(0, str(ROOT / "model"))

from bpe_tokenizer import BPETokenizer
from gpt2 import GPT2LanguageModel


# ==========================================
# CONFIGURATION
# ==========================================

BATCH_SIZE = 8
BLOCK_SIZE = 128
MAX_ITERS = 1000
EVAL_INTERVAL = 100
EVAL_ITERS = 20

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0

VOCAB_SIZE = 512
N_LAYER = 4
EMBED_DIM = 256
NUM_QUERY_HEADS = 8
NUM_KV_HEADS = 2
DROPOUT = 0.1

SEED = 42

DEVICE = torch.device("cpu")

torch.manual_seed(SEED)
torch.set_num_threads(4)


# ==========================================
# DIRECTORIES
# ==========================================

DATA_PATH = ROOT / "data" / "input.txt"
TOKENIZER_PATH = ROOT / "tokenizer" / "bpe_tokenizer.json"

OUTPUT_DIR = ROOT / "outputs"
CHECKPOINT_DIR = ROOT / "checkpoints"

OUTPUT_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True)


# ==========================================
# LOAD DATASET
# ==========================================

print("=" * 60)
print("GPT-2 SHAKESPEARE TRAINING")
print("=" * 60)

print("\nDevice:", DEVICE)

text = DATA_PATH.read_text(encoding="utf-8")

split_index = int(len(text) * 0.90)

train_text = text[:split_index]
val_text = text[split_index:]

print("\nDataset loaded.")
print("Total characters:", len(text))
print("Training characters:", len(train_text))
print("Validation characters:", len(val_text))


# ==========================================
# LOAD CUSTOM BPE TOKENIZER
# ==========================================

tokenizer = BPETokenizer()
tokenizer.load(str(TOKENIZER_PATH))

print("\nBPE tokenizer loaded.")
print("Vocabulary size:", len(tokenizer.vocab))


# ==========================================
# ENCODE DATASET
# ==========================================

print("\nEncoding Shakespeare dataset...")

train_ids = torch.tensor(
    tokenizer.encode(train_text),
    dtype=torch.long,
)

val_ids = torch.tensor(
    tokenizer.encode(val_text),
    dtype=torch.long,
)

print("Training tokens:", len(train_ids))
print("Validation tokens:", len(val_ids))

if len(train_ids) <= BLOCK_SIZE or len(val_ids) <= BLOCK_SIZE:
    raise ValueError("Dataset does not contain enough tokens for the selected block size.")


# ==========================================
# BATCH GENERATION
# ==========================================

def get_batch(data):
    """
    Generate random input and target sequences.

    The target is the next token at each position.
    """

    starts = torch.randint(
        len(data) - BLOCK_SIZE - 1,
        (BATCH_SIZE,),
    )

    x = torch.stack([
        data[start:start + BLOCK_SIZE]
        for start in starts
    ])

    y = torch.stack([
        data[start + 1:start + BLOCK_SIZE + 1]
        for start in starts
    ])

    return x.to(DEVICE), y.to(DEVICE)


# ==========================================
# BUILD MODEL
# ==========================================

print("\nBuilding GPT-2 model...")

model = GPT2LanguageModel(
    vocab_size=VOCAB_SIZE,
    block_size=BLOCK_SIZE,
    n_layer=N_LAYER,
    embed_dim=EMBED_DIM,
    num_query_heads=NUM_QUERY_HEADS,
    num_kv_heads=NUM_KV_HEADS,
    dropout=DROPOUT,
).to(DEVICE)

total_parameters = sum(
    p.numel() for p in model.parameters()
)

print("Model parameters:", f"{total_parameters:,}")


# ==========================================
# OPTIMIZER
# ==========================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)


# ==========================================
# EVALUATION FUNCTION
# ==========================================

@torch.no_grad()
def estimate_loss():
    model.eval()

    results = {}

    for split_name, data in [
        ("train", train_ids),
        ("val", val_ids),
    ]:
        losses = torch.zeros(EVAL_ITERS)

        for i in range(EVAL_ITERS):
            x, y = get_batch(data)
            _, loss = model(x, y)
            losses[i] = loss.item()

        results[split_name] = losses.mean().item()

    model.train()

    return results


# ==========================================
# TRAINING
# ==========================================

print("\nStarting training...")
print("Maximum iterations:", MAX_ITERS)
print("Batch size:", BATCH_SIZE)
print("Sequence length:", BLOCK_SIZE)
print("\n" + "=" * 60)

start_time = time.time()

best_val_loss = float("inf")
training_history = []

model.train()

for iteration in range(1, MAX_ITERS + 1):

    # Evaluate periodically
    if iteration == 1 or iteration % EVAL_INTERVAL == 0:
        losses = estimate_loss()

        elapsed = time.time() - start_time

        print(
            f"Step {iteration:4d}/{MAX_ITERS} | "
            f"Train loss: {losses['train']:.4f} | "
            f"Validation loss: {losses['val']:.4f} | "
            f"Time: {elapsed / 60:.2f} min"
        )

        training_history.append({
            "iteration": iteration,
            "train_loss": losses["train"],
            "val_loss": losses["val"],
        })

        # Save best checkpoint
        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]

            torch.save(
                {
                    "iteration": iteration,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_loss": best_val_loss,
                    "model_config": {
                        "vocab_size": VOCAB_SIZE,
                        "block_size": BLOCK_SIZE,
                        "n_layer": N_LAYER,
                        "embed_dim": EMBED_DIM,
                        "num_query_heads": NUM_QUERY_HEADS,
                        "num_kv_heads": NUM_KV_HEADS,
                        "dropout": DROPOUT,
                    },
                },
                CHECKPOINT_DIR / "best_model.pt",
            )

    # Get training batch
    x, y = get_batch(train_ids)

    # Forward pass
    _, loss = model(x, y)

    # Backward pass
    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    # Prevent excessively large gradients
    nn.utils.clip_grad_norm_(
        model.parameters(),
        GRAD_CLIP,
    )

    # Update model weights
    optimizer.step()


# ==========================================
# SAVE FINAL MODEL
# ==========================================

final_losses = estimate_loss()

torch.save(
    {
        "iteration": MAX_ITERS,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "validation_loss": final_losses["val"],
        "model_config": {
            "vocab_size": VOCAB_SIZE,
            "block_size": BLOCK_SIZE,
            "n_layer": N_LAYER,
            "embed_dim": EMBED_DIM,
            "num_query_heads": NUM_QUERY_HEADS,
            "num_kv_heads": NUM_KV_HEADS,
            "dropout": DROPOUT,
        },
    },
    CHECKPOINT_DIR / "final_model.pt",
)


# ==========================================
# SAVE LOSS HISTORY
# ==========================================

history_path = OUTPUT_DIR / "training_history.csv"

with history_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["iteration", "train_loss", "val_loss"],
    )

    writer.writeheader()
    writer.writerows(training_history)


# ==========================================
# TRAINING SUMMARY
# ==========================================

total_time = time.time() - start_time

print("\n" + "=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)

print("Final training loss:", round(final_losses["train"], 4))
print("Final validation loss:", round(final_losses["val"], 4))
print("Best validation loss:", round(best_val_loss, 4))
print("Training time:", round(total_time / 60, 2), "minutes")

print("\nSaved files:")
print("Best checkpoint:", CHECKPOINT_DIR / "best_model.pt")
print("Final checkpoint:", CHECKPOINT_DIR / "final_model.pt")
print("Loss history:", history_path)

print("\nALL TRAINING STEPS COMPLETED!")
