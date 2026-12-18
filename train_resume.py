import sys
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "tokenizer"))
sys.path.insert(0, str(ROOT / "model"))

from bpe_tokenizer import BPETokenizer
from gpt2 import GPT2LanguageModel


# ==========================================
# CONFIGURATION
# ==========================================

BATCH_SIZE = 8
ADDITIONAL_ITERS = 4000
EVAL_INTERVAL = 100
EVAL_ITERS = 20

LEARNING_RATE = 3e-4
GRAD_CLIP = 1.0

DEVICE = torch.device("cpu")

torch.manual_seed(42)
torch.set_num_threads(4)

DATA_PATH = ROOT / "data" / "input.txt"
TOKENIZER_PATH = ROOT / "tokenizer" / "bpe_tokenizer.json"

OUTPUT_DIR = ROOT / "outputs"
CHECKPOINT_DIR = ROOT / "checkpoints"

SOURCE_CHECKPOINT = CHECKPOINT_DIR / "final_model.pt"

BEST_CHECKPOINT = CHECKPOINT_DIR / "continued_best_model.pt"
FINAL_CHECKPOINT = CHECKPOINT_DIR / "continued_final_model.pt"

OLD_HISTORY = OUTPUT_DIR / "training_history.csv"
NEW_HISTORY = OUTPUT_DIR / "continued_training_history.csv"


# ==========================================
# LOAD DATA
# ==========================================

print("=" * 60)
print("RESUMING GPT-2 SHAKESPEARE TRAINING")
print("=" * 60)

text = DATA_PATH.read_text(encoding="utf-8")

split_index = int(len(text) * 0.90)

train_text = text[:split_index]
val_text = text[split_index:]


# ==========================================
# LOAD TOKENIZER
# ==========================================

tokenizer = BPETokenizer()
tokenizer.load(str(TOKENIZER_PATH))

print("\nTokenizer loaded.")
print("Vocabulary size:", len(tokenizer.vocab))


# ==========================================
# ENCODE DATA
# ==========================================

print("\nEncoding dataset...")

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


# ==========================================
# LOAD PREVIOUS CHECKPOINT
# ==========================================

print("\nLoading previous checkpoint...")

checkpoint = torch.load(
    SOURCE_CHECKPOINT,
    map_location=DEVICE,
)

config = checkpoint["model_config"]

BLOCK_SIZE = config["block_size"]
START_ITERATION = checkpoint["iteration"]
TOTAL_ITERATIONS = START_ITERATION + ADDITIONAL_ITERS

print("Previous iteration:", START_ITERATION)
print("Additional iterations:", ADDITIONAL_ITERS)
print("Target total iterations:", TOTAL_ITERATIONS)


# ==========================================
# BUILD MODEL AND RESTORE WEIGHTS
# ==========================================

model = GPT2LanguageModel(**config).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])

print("Model weights restored.")


# ==========================================
# RESTORE OPTIMIZER
# ==========================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.1,
)

optimizer.load_state_dict(
    checkpoint["optimizer_state_dict"]
)

print("Optimizer state restored.")


# ==========================================
# BATCH GENERATION
# ==========================================

def get_batch(data):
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
# EVALUATION
# ==========================================

@torch.no_grad()
def estimate_loss():
    model.eval()

    results = {}

    for name, data in [
        ("train", train_ids),
        ("val", val_ids),
    ]:
        losses = torch.zeros(EVAL_ITERS)

        for i in range(EVAL_ITERS):
            x, y = get_batch(data)
            _, loss = model(x, y)
            losses[i] = loss.item()

        results[name] = losses.mean().item()

    model.train()

    return results


# ==========================================
# CHECKPOINT HELPER
# ==========================================

def save_checkpoint(path, iteration, validation_loss):
    torch.save(
        {
            "iteration": iteration,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_loss": validation_loss,
            "model_config": config,
        },
        path,
    )


# ==========================================
# RESTORE TRAINING HISTORY
# ==========================================

history = []

if OLD_HISTORY.exists():
    with OLD_HISTORY.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            history.append({
                "iteration": int(row["iteration"]),
                "train_loss": float(row["train_loss"]),
                "val_loss": float(row["val_loss"]),
            })

best_val_loss = checkpoint["validation_loss"]

# Preserve the starting checkpoint as the best
# until a later evaluation improves its loss.
save_checkpoint(
    BEST_CHECKPOINT,
    START_ITERATION,
    best_val_loss,
)

print("\nPrevious best validation loss:", round(best_val_loss, 4))


# ==========================================
# CONTINUED TRAINING
# ==========================================

print("\nStarting continued training...")
print("=" * 60)

start_time = time.time()

model.train()

for iteration in range(
    START_ITERATION + 1,
    TOTAL_ITERATIONS + 1,
):

    if iteration % EVAL_INTERVAL == 0:
        losses = estimate_loss()

        elapsed = time.time() - start_time

        print(
            f"Step {iteration:4d}/{TOTAL_ITERATIONS} | "
            f"Train loss: {losses['train']:.4f} | "
            f"Validation loss: {losses['val']:.4f} | "
            f"Time: {elapsed / 60:.2f} min"
        )

        history.append({
            "iteration": iteration,
            "train_loss": losses["train"],
            "val_loss": losses["val"],
        })

        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]

            save_checkpoint(
                BEST_CHECKPOINT,
                iteration,
                best_val_loss,
            )

            print("  New best checkpoint saved!")

    x, y = get_batch(train_ids)

    _, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    nn.utils.clip_grad_norm_(
        model.parameters(),
        GRAD_CLIP,
    )

    optimizer.step()


# ==========================================
# FINAL EVALUATION AND SAVE
# ==========================================

final_losses = estimate_loss()

save_checkpoint(
    FINAL_CHECKPOINT,
    TOTAL_ITERATIONS,
    final_losses["val"],
)


# ==========================================
# SAVE COMBINED HISTORY
# ==========================================

with NEW_HISTORY.open(
    "w",
    newline="",
    encoding="utf-8",
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "iteration",
            "train_loss",
            "val_loss",
        ],
    )

    writer.writeheader()
    writer.writerows(history)


# ==========================================
# SUMMARY
# ==========================================

elapsed = time.time() - start_time

print("\n" + "=" * 60)
print("CONTINUED TRAINING COMPLETED")
print("=" * 60)

print("Total iterations:", TOTAL_ITERATIONS)
print("Final training loss:", round(final_losses["train"], 4))
print("Final validation loss:", round(final_losses["val"], 4))
print("Best validation loss:", round(best_val_loss, 4))
print("Additional training time:", round(elapsed / 60, 2), "minutes")

print("\nSaved files:")
print(BEST_CHECKPOINT)
print(FINAL_CHECKPOINT)
print(NEW_HISTORY)

print("\nCONTINUED TRAINING FINISHED!")
