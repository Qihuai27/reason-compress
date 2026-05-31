from __future__ import annotations

import importlib
import inspect
from pathlib import Path
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


TEST_MODULES = [
    "tests.test_hotpot_loader",
    "tests.test_pack_evidence_validator",
    "tests.test_env_step",
    "tests.test_metrics",
    "tests.test_supervision_builder",
]


def main() -> None:
    failures: list[str] = []
    total = 0
    for module_name in TEST_MODULES:
        module = importlib.import_module(module_name)
        for name, fn in sorted(vars(module).items()):
            if not name.startswith("test_") or not callable(fn):
                continue
            total += 1
            try:
                params = inspect.signature(fn).parameters
                if "tmp_path" in params:
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        fn(Path(tmp_dir))
                else:
                    fn()
            except Exception:
                failures.append(f"{module_name}.{name}\n{traceback.format_exc()}")
    if failures:
        print("\n\n".join(failures))
        raise SystemExit(1)
    print(f"{total} no-pytest tests passed")


if __name__ == "__main__":
    main()
