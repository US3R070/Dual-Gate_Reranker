"""Trains the grid (experiments.DEFAULT_GRID x seeds) one run at a time, resumable after a shutdown.

    .venv\\Scripts\\python.exe src\\run_grid.py                            # seeds 0 1 2
    .venv\\Scripts\\python.exe src\\run_grid.py --seeds 0                  # one seed only
    .venv\\Scripts\\python.exe src\\run_grid.py --experiments F5 D5 --seeds 0

A run counts as finished once checkpoints/<code>_seed<seed>/model.pt exists; finished runs are skipped.
Seed-major order (all experiments for seed 0 first) so a partial grid is already comparable.
"""
import argparse
import subprocess
import sys
from pathlib import Path

from experiments import DEFAULT_GRID, EXPERIMENTS
from train import CHECKPOINT_DIR, LOG_DIR

TRAIN_SCRIPT = Path(__file__).with_name("train.py")
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def keep_system_awake():
    """Asks Windows not to idle-sleep while this process lives (no settings change; a closed lid still sleeps)."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def is_finished(run_name):
    return (CHECKPOINT_DIR / run_name / "model.pt").exists()


def train_one(code, seed):
    """Starts train.py in a fresh process; a half-written log from an interrupted attempt is removed first."""
    (LOG_DIR / f"{code}_seed{seed}.jsonl").unlink(missing_ok=True)
    command = [sys.executable, str(TRAIN_SCRIPT), "--experiment", code, "--seed", str(seed)]
    subprocess.run(command, check=True)


def run_grid(codes, seeds):
    pending = [(code, seed) for seed in seeds for code in codes if not is_finished(f"{code}_seed{seed}")]
    print(f"[grid] {len(pending)} runs to do: {[f'{code}_seed{seed}' for code, seed in pending]}", flush=True)
    for position, (code, seed) in enumerate(pending, start=1):
        print(f"[grid] start {position}/{len(pending)}: {code}_seed{seed}", flush=True)
        train_one(code, seed)
        print(f"[grid] done {code}_seed{seed}", flush=True)
    print("[grid] all runs finished", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train every experiment of the ablation grid.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--experiments", nargs="+", choices=sorted(EXPERIMENTS), default=DEFAULT_GRID)
    args = parser.parse_args()
    keep_system_awake()
    run_grid(args.experiments, args.seeds)
