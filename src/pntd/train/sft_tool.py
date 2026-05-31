from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PACK_EVIDENCE LoRA.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run:
        result = {
            "status": "dry_run",
            "base_model": args.base_model,
            "train_jsonl_exists": Path(args.train_jsonl).exists(),
            "output_dir": args.output_dir,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "max_steps": args.max_steps,
            "bf16": args.bf16,
        }
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    try:
        import accelerate  # noqa: F401
        import peft  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Missing optional training dependencies. Install with: uv pip install -e '.[model]'. "
            "On a GPU machine, configure HF_HOME/HF_HUB_CACHE before running."
        ) from exc
    raise SystemExit("SFT training loop is scaffolded; add trainer integration for real GPU runs.")


if __name__ == "__main__":
    main()
