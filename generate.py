import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tokenizer"))
sys.path.insert(0, str(ROOT / "model"))

from bpe_tokenizer import BPETokenizer
from gpt2 import GPT2LanguageModel


CHECKPOINTS = {
    "best": ROOT / "checkpoints" / "best_model.pt",
    "final": ROOT / "checkpoints" / "final_model.pt",
    "continued-best": ROOT / "checkpoints" / "continued_best_model.pt",
    "continued-final": ROOT / "checkpoints" / "continued_final_model.pt",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Shakespeare-style text with the custom GPT-2 model."
    )
    parser.add_argument(
        "--checkpoint",
        choices=CHECKPOINTS,
        default="continued-best",
        help="Checkpoint to use (default: continued-best).",
    )
    parser.add_argument(
        "--prompt",
        default="ROMEO:\n",
        help="Text prompt used to start generation.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=300,
        help="Maximum number of tokens to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Top-k sampling limit.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output file path.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")
    if args.temperature <= 0:
        parser.error("--temperature must be greater than zero.")
    if args.top_k < 1:
        parser.error("--top-k must be positive.")

    return args


def main():
    args = parse_args()
    device = torch.device("cpu")
    torch.manual_seed(args.seed)

    checkpoint_path = CHECKPOINTS[args.checkpoint]
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    tokenizer_path = ROOT / "tokenizer" / "bpe_tokenizer.json"
    tokenizer = BPETokenizer()
    tokenizer.load(str(tokenizer_path))

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = GPT2LanguageModel(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    input_ids = torch.tensor(
        [tokenizer.encode(args.prompt)],
        dtype=torch.long,
        device=device,
    )

    if input_ids.shape[1] == 0:
        raise ValueError("The prompt produced no tokens.")

    with torch.inference_mode():
        generated_ids = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )

    generated_text = tokenizer.decode(generated_ids[0].tolist())

    output_path = args.output
    if output_path is None:
        output_name = {
            "best": "generated_shakespeare_best.txt",
            "final": "generated_shakespeare.txt",
            "continued-best": "generated_shakespeare_improved.txt",
            "continued-final": "generated_shakespeare_continued_final.txt",
        }[args.checkpoint]
        output_path = ROOT / "outputs" / output_name

    output_path = output_path.expanduser()
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(generated_text, encoding="utf-8")

    print("=" * 60)
    print("SHAKESPEARE TEXT GENERATION")
    print("=" * 60)
    print("Checkpoint:", checkpoint_path.name)
    print("Training iteration:", checkpoint.get("iteration", "unknown"))
    print("Validation loss:", checkpoint.get("validation_loss", "unknown"))
    print("Temperature:", args.temperature)
    print("Top-k:", args.top_k)
    print("\nGenerated text:\n")
    print(generated_text)
    print("\nSaved to:", output_path)


if __name__ == "__main__":
    main()
