"""Run the project end to end: python -m creditguard.pipeline [data|eda|compare|tune|train|all]"""

import argparse
import os
import subprocess
import sys

# About two thirds of the cores, most of them for the slow SVM, so the computer stays usable.
CORES = os.cpu_count() or 4
WORKERS = {"logreg": 1, "xgb": 1, "rf": max(1, CORES // 5), "svm": max(1, CORES // 3)}
COMPARE = [["creditguard.compare", m, "--jobs", str(n)] for m, n in WORKERS.items()]
# Jobs inside a stage are independent and run side by side.
STAGES = {
    "data": [["creditguard.pipeline", "_prepare"]],
    "eda": [["creditguard.eda"]],
    "compare": COMPARE,
    "tune": [["creditguard.tune"], ["creditguard.tune", "--monotone"]],
    "train": [["creditguard.train"]],
}


def run_stage(name: str) -> None:
    print(f"== {name}", flush=True)
    env = os.environ | {"OMP_NUM_THREADS": "1", "PYTHONUTF8": "1"}
    running = [subprocess.Popen([sys.executable, "-m", *job], env=env) for job in STAGES[name]]
    if any([process.wait() for process in running]):
        raise SystemExit(f"Stage '{name}' failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=[*STAGES, "all", "_prepare"])
    stage = parser.parse_args().stage
    if stage == "_prepare":
        from .data import prepare

        print(f"{len(prepare()):,} clients ready")
        return
    for name in STAGES if stage == "all" else [stage]:
        run_stage(name)


if __name__ == "__main__":
    main()
