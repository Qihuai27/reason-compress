from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Alternating controller/tool adaptation scaffold.")
    parser.add_argument("--controller", required=True)
    parser.add_argument("--tool", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-examples", type=int, default=1000)
    parser.add_argument("--outer-iters", type=int, default=3)
    parser.add_argument("--controller-steps", type=int, default=200)
    parser.add_argument("--tool-steps", type=int, default=200)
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
        "split": args.split,
        "max_examples": args.max_examples,
        "outer_iters": args.outer_iters,
        "controller_steps": args.controller_steps,
        "tool_steps": args.tool_steps,
        "schedule": [
            "freeze tool, update controller",
            "collect on-policy tool calls",
            "freeze controller, adapt tool LoRA on selected paragraphs",
        ],
    }
    (out_dir / "dry_run.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not args.dry_run:
        raise SystemExit("Real alternating adaptation requires a model-policy backend; rerun with --dry-run on Mac.")


if __name__ == "__main__":
    main()
