"""Generate text from a trusted ARC-LM checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .arc_lm import generate
from .data import ByteTokenizer
from .train import load_checkpoint


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("prompt")
    parser.add_argument("--n-new", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", help="optional text output path")
    parser.add_argument("--logps-output", help="optional JSON output for token log-probabilities")
    args = parser.parse_args(argv)

    model, _ = load_checkpoint(args.checkpoint, args.device)
    tokenizer = ByteTokenizer()
    prompt_ids = tokenizer.encode(args.prompt, add_eos=False)
    if prompt_ids.size == 0:
        raise ValueError("generation prompt must not be empty")
    prompt = torch.from_numpy(prompt_ids).long().unsqueeze(0).to(args.device)
    new_tokens, logps = generate(
        model, prompt, n_new=args.n_new, temperature=args.temperature,
        top_k=args.top_k,
    )
    text = tokenizer.decode(new_tokens[0].tolist())
    print(text)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    if args.logps_output:
        Path(args.logps_output).write_text(
            json.dumps({"logps": logps[0].float().cpu().tolist()}, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
