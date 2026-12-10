"""Experiment plumbing: YAML configs with command-line overrides, per-worker caches, provenance, and output paths.

Every experiment reads configs/<name>.yaml. `preset=smoke` merges the file's `smoke:` block (a seconds-scale run);
any other `key=value` argument overrides a field, e.g. `python experiments/noise_matched.py seeds=10 workers=4`.
"""
from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from .data import PARTITIONS, load_data
from .noise import NoiseFactory
from .pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("sfi")
_CACHE: Dict[str, object] = {}


def load_config(name: str, argv: Optional[List[str]] = None) -> DictConfig:
    """Load configs/<name>.yaml, apply `preset=...` and dotlist overrides."""
    argv = sys.argv[1:] if argv is None else argv
    cfg = OmegaConf.load(ROOT / "configs" / f"{name}.yaml")
    cli = OmegaConf.from_dotlist(argv)
    preset = cli.pop("preset", None)
    if preset:
        cfg = OmegaConf.merge(cfg, cfg.get(preset, {}))
    cfg = OmegaConf.merge(cfg, cli)
    for k in ("smoke",):
        if k in cfg:
            cfg.pop(k)
    cfg.name = name
    cfg.preset = preset or "paper"
    return cfg


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")


def out_dir(cfg: DictConfig) -> Path:
    """results/<name> for the paper preset, results/<name>_<preset> otherwise."""
    d = ROOT / "results" / (cfg.name if cfg.preset == "paper" else f"{cfg.name}_{cfg.preset}")
    d.mkdir(parents=True, exist_ok=True)
    return d


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save_provenance(cfg: DictConfig, d: Path, started: float) -> None:
    """Write the resolved config and the environment next to the outputs."""
    import numpy
    import ortools
    import scipy

    OmegaConf.save(cfg, d / "config.yaml")
    env = dict(python=platform.python_version(), platform=platform.platform(), numpy=numpy.__version__,
               pandas=pd.__version__, scipy=scipy.__version__, ortools=ortools.__version__, commit=git_commit(),
               minutes=round((time.time() - started) / 60, 2))
    (d / "environment.json").write_text(json.dumps(env, indent=1))


def pipelines(parts: Optional[List[str]] = None) -> Dict[str, Pipeline]:
    """Per-process cache of partition pipelines (loaded once per worker)."""
    if "pipes" not in _CACHE:
        probs, df, nw = load_data()
        _CACHE["frames"] = (probs, df, nw)
        _CACHE["pipes"] = {}
    probs, df, nw = _CACHE["frames"]
    pipes = _CACHE["pipes"]
    for p in parts or PARTITIONS:
        if p not in pipes:
            pipes[p] = Pipeline(p, probs, df, nw)
    return pipes


def factory() -> NoiseFactory:
    """Per-process cache of the data-grounded noise factory."""
    if "factory" not in _CACHE:
        pipelines([])
        probs, df, _ = _CACHE["frames"]
        _CACHE["factory"] = NoiseFactory(probs, df)
    return _CACHE["factory"]


def cached(key: str, build):
    """Generic per-process cache (e.g. clean trajectories that every task of a worker reuses)."""
    if key not in _CACHE:
        _CACHE[key] = build()
    return _CACHE[key]


def write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
    logger.info("wrote %s (%d rows)", path.relative_to(ROOT), len(df))
