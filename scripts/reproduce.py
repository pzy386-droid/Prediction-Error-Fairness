"""Run every experiment of the paper and its extended version one after another (never two process pools at once).

    python scripts/reproduce.py                 # all experiments, paper settings (several hours on 6 workers)
    python scripts/reproduce.py preset=smoke    # every experiment in seconds-to-minutes mode
    python scripts/reproduce.py only=noise_matched,matched_protocol workers=4

Finished experiments leave results/<name>/environment.json and are skipped on rerun (pass force=true to redo them).
Logs go to results/logs/<name>.log. The order matters: trajectories reads matched_protocol thresholds and the
robust_lambda calibration.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["table2_clean", "residual_audit", "order_separation", "noise_matched", "mechanism_frozen", "local_repair",
         "matched_protocol", "metric_sensitivity", "synthetic_benchmark", "robust_lambda", "trajectories",
         "hcpi_diagnostic"]


def main() -> None:
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    only = args.pop("only", None)
    force = args.pop("force", "false").lower() == "true"
    names = only.split(",") if only else ORDER
    preset = args.get("preset", "paper")
    logs = ROOT / "results" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    passthrough = [f"{k}={v}" for k, v in args.items()]
    for name in names:
        done = ROOT / "results" / (name if preset == "paper" else f"{name}_{preset}") / "environment.json"
        if done.exists() and not force:
            print(f"[skip] {name} (already finished)", flush=True)
            continue
        cmd = [sys.executable, str(ROOT / "experiments" / f"{name}.py")] + passthrough
        t0 = time.time()
        print(f"[run ] {name}: {' '.join(cmd[1:])}", flush=True)
        with open(logs / f"{name}{'' if preset == 'paper' else '_' + preset}.log", "w") as log:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"[{'ok' if rc == 0 else 'FAIL'}] {name} in {(time.time() - t0) / 60:.1f} min", flush=True)
        if rc != 0:
            sys.exit(rc)


if __name__ == "__main__":
    main()
