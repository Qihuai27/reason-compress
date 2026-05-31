from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pntd.eval.run_eval import run_eval


ABLATIONS = {
    "oracle_selector_oracle_tool": ("oracle", "oracle"),
    "oracle_selector_heuristic_tool": ("oracle", "heuristic"),
    "heuristic_selector_oracle_tool": ("heuristic", "oracle"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run oracle decomposition ablations.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default=None)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for name, (controller, tool) in ABLATIONS.items():
        metrics = run_eval(
            config_path=args.config,
            controller=controller,
            tool=tool,
            split=args.split,
            max_examples=args.max_examples,
            out=out_dir / name,
        )
        summary[name] = metrics

    if "oracle_selector_heuristic_tool" in summary:
        summary["oracle_selector_learned_tool_support_f1"] = summary["oracle_selector_heuristic_tool"].get(
            "support_f1", 0.0
        )
    if "heuristic_selector_oracle_tool" in summary:
        summary["learned_selector_oracle_tool_support_f1"] = summary["heuristic_selector_oracle_tool"].get(
            "support_f1", 0.0
        )

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
