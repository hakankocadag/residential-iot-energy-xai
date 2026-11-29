"""End-to-end reproducibility runner for residential-iot-energy-xai.

Executes scripts 01 through 06 sequentially and prints per-step status and runtime.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "src/01_data_audit.py",
    "src/02_eda_visuals.py",
    "src/03_outliers_and_vif.py",
    "src/04_autonomous_literature_experiments.py",
    "src/05_modular_pipeline_tournament.py",
    "src/06_spatial_house_and_3d_twin.py",
]


def main() -> None:
    """Run all pipeline scripts in deterministic order."""
    print("=" * 78)
    print("RESIDENTIAL IOT ENERGY XAI — FULL REPRODUCIBILITY PIPELINE")
    print("=" * 78)
    t_total = time.perf_counter()

    for idx, rel_script in enumerate(SCRIPTS, start=1):
        script_path = PROJECT_ROOT / rel_script
        print(f"\n[{idx}/{len(SCRIPTS)}] Running {rel_script} ...")
        t0 = time.perf_counter()
        result = subprocess.run([sys.executable, str(script_path)], cwd=str(PROJECT_ROOT))
        elapsed = time.perf_counter() - t0
        if result.returncode != 0:
            print(f"[FAIL] {rel_script} exited with code {result.returncode} after {elapsed:.2f}s.")
            sys.exit(result.returncode)
        print(f"[DONE] {rel_script} completed in {elapsed:.2f}s.")

    total_elapsed = time.perf_counter() - t_total
    print("\n" + "=" * 78)
    print(f"ALL {len(SCRIPTS)} PIPELINE STAGES COMPLETED SUCCESSFULLY IN {total_elapsed:.2f}s")
    print("=" * 78)


if __name__ == "__main__":
    main()
