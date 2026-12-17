"""Master Pipeline Runner: Execute Phases 1 through 5 sequentially."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

STEPS = [
    ("Phase 1 — Environment & Data Verification", [sys.executable, "-m", "src.phase1_verify"]),
    ("Phase 2 — Exploratory Data Analysis", [sys.executable, "-m", "src.eda"]),
    ("Phase 3 — Feature Engineering Verification", [sys.executable, "-m", "src.features"]),
    ("Phase 4 — Model Training, CV & SHAP", [sys.executable, "-m", "src.train"]),
    ("Phase 5 — Batch Risk Scoring & Retention Ledger", [sys.executable, "-m", "src.scoring"]),
]


def main() -> int:
    """Run all five Python pipeline stages and halt immediately on any failure."""
    project_root = Path(__file__).resolve().parent
    summary: list[dict[str, str | int]] = []

    for label, cmd in STEPS:
        print(f"\n=== Running {label} ===", flush=True)
        completed = subprocess.run(cmd, cwd=project_root, check=False)
        summary.append({"step": label, "returncode": completed.returncode})
        if completed.returncode != 0:
            print(f"\nFAILED at: {label} (exit code {completed.returncode})", file=sys.stderr)
            return completed.returncode

    print("\n=== ALL PHASES 1-5 COMPLETED SUCCESSFULLY ===")
    print(json.dumps(summary, indent=2))
    print("\nNext: launch the Phase 6 dashboard via `streamlit run app.py`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
