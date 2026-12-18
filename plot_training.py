import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(
        description="Plot GPT-2 training and validation loss."
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=ROOT / "outputs" / "training_history.csv",
        help="Path to the training history CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "loss_curve.png",
        help="Path where the loss graph will be saved.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the graph after saving it.",
    )
    args = parser.parse_args()

    history_path = args.history
    output_path = args.output

    if not history_path.is_absolute():
        history_path = ROOT / history_path

    if not output_path.is_absolute():
        output_path = ROOT / output_path

    iterations = []
    train_losses = []
    val_losses = []

    with history_path.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            iterations.append(int(row["iteration"]))
            train_losses.append(float(row["train_loss"]))
            val_losses.append(float(row["val_loss"]))

    if not iterations:
        raise ValueError(f"No training records found in {history_path}")

    plt.figure(figsize=(10, 6))
    plt.plot(iterations, train_losses, marker="o", label="Training Loss")
    plt.plot(iterations, val_losses, marker="o", label="Validation Loss")
    plt.xlabel("Training Iterations")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("GPT-2 Shakespeare Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    print("Loss graph saved:", output_path)

    if args.show:
        plt.show()

    plt.close()


if __name__ == "__main__":
    main()
