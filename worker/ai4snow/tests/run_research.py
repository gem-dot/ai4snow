"""Run independent research suites in the CV environment without mixing their imports."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES = (
    "avatar",
    "experiments/motionbert_lite",
    "motion_selection",
    "ski_motion",
    "stage2A",
    "stage2B",
    "stage3A",
    "stage3B",
    "world_action_model",
)


def main():
    failed = []
    for suite in SUITES:
        print(f"\n--- {suite} ---", flush=True)
        # Several experiments have different modules named motion_loader or canonicalizer.
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT / suite), str(ROOT))))
        result = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short", suite],
            cwd=ROOT,
            env=env,
        )
        if result.returncode:
            failed.append(suite)
    if failed:
        sys.exit("Failed suites: " + ", ".join(failed))


if __name__ == "__main__":
    main()
