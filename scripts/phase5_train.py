"""PHASE 5b - Train all configured (model, variant, seed) runs, one after another.

Order: seed by seed, main experiments first (A_raw, B_pre, B_seg), then the ablations, so
that partial results are already meaningful if the queue is interrupted. Finished runs are
skipped (results and weights both exist), so the script can simply be restarted to resume.
    .venv\\Scripts\\python scripts\\phase5_train.py                     # everything
    .venv\\Scripts\\python scripts\\phase5_train.py --models smallcnn   # subset
    .venv\\Scripts\\python scripts\\phase5_train.py --dry-run           # list the queue
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from ovarian.config import load_config  # noqa: E402
from ovarian.models.train import run_name, train_run  # noqa: E402

MAIN = ("A_raw", "B_pre", "B_seg")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    p5 = cfg["phase5"]
    seeds = args.seeds or p5["seeds"]
    queue = []
    for main_first in (True, False):
        for seed in seeds:
            for m, mc in p5["models"].items():
                if args.models and m not in args.models:
                    continue
                for v in mc["variants"]:
                    if (v in MAIN) != main_first or (args.variants and v not in args.variants):
                        continue
                    queue.append((m, v, seed))
    log_file = cfg["paths"]["outputs"] / "phase5" / "train_log.txt"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(f"queue: {len(queue)} runs; torch threads {torch.get_num_threads()}")
    for i, (m, v, s) in enumerate(queue, 1):
        log(f"[{i}/{len(queue)}] {run_name(m, v, s)}")
        if not args.dry_run:
            train_run(cfg, m, v, s, log)


if __name__ == "__main__":
    main()
