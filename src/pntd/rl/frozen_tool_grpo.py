from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Frozen-tool GRPO scaffold.")
    parser.add_argument("--controller", required=True)
    parser.add_argument("--tool", required=True)
    parser.add_argument("--tool-mode", default="frozen")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--max-examples", type=int, default=1000)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "dry_run" if args.dry_run else "not_implemented",
        "controller": args.controller,
        "tool": args.tool,
        "tool_mode": args.tool_mode,
        "split": args.split,
        "max_examples": args.max_examples,
        "group_size": args.group_size,
        "objective": "loss = -sum_j A_j * sum_t logprob(action_jt|state_jt) + beta_kl * KL",
    }
    (out_dir / "dry_run.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not args.dry_run:
        raise SystemExit("Real GRPO updates require a model-policy backend; rerun with --dry-run on Mac.")


if __name__ == "__main__":
    main()
