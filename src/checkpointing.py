# src/checkpointing.py
import os
import json
import time
import random
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch


def _atomic_save(obj: Dict[str, Any], path: str) -> None:
    """Write checkpoint atomically to avoid corruption on interruption."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def get_rng_state() -> Dict[str, Any]:
    state = {
        "python_random": random.getstate(),
        "numpy_random": np.random.get_state(),
        "torch_random": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_random_all"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: Dict[str, Any]) -> None:
    if not state:
        return
    try:
        random.setstate(state.get("python_random"))
        np.random.set_state(state.get("numpy_random"))
        torch.set_rng_state(state.get("torch_random"))
        if torch.cuda.is_available() and "torch_cuda_random_all" in state:
            torch.cuda.set_rng_state_all(state["torch_cuda_random_all"])
    except Exception:
        # If anything mismatches, just skip (safe fallback)
        pass


def save_full_checkpoint(
    *,
    engine,
    path: str,
    epoch: int,
    best_val_loss: float,
    cfg: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    payload: Dict[str, Any] = {
        "meta": {
            "epoch": int(epoch),
            "best_val_loss": float(best_val_loss),
            "time": time.time(),
        },
        "model_state_dict": engine.model.state_dict(),
        "optimizer_state_dict": engine.optimizer.state_dict(),
        "scheduler_state_dict": engine.scheduler.state_dict() if engine.scheduler else None,
        "scaler_state_dict": engine.scaler.state_dict() if getattr(engine, "scaler", None) else None,
        "rng_state": get_rng_state(),
        "cfg": cfg or {},
        "extra": extra or {},
    }
    _atomic_save(payload, path)


def load_full_checkpoint(
    *,
    engine,
    path: str,
    strict: bool = True,
    restore_rng: bool = True,
) -> Tuple[int, float, Dict[str, Any], Dict[str, Any]]:
    ckpt = torch.load(path, map_location=engine.device)

    engine.model.load_state_dict(ckpt["model_state_dict"], strict=strict)
    engine.optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    if engine.scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        engine.scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    if getattr(engine, "scaler", None) is not None and ckpt.get("scaler_state_dict") is not None:
        engine.scaler.load_state_dict(ckpt["scaler_state_dict"])

    if restore_rng:
        set_rng_state(ckpt.get("rng_state", {}))

    epoch = int(ckpt.get("meta", {}).get("epoch", -1))
    best = float(ckpt.get("meta", {}).get("best_val_loss", float("inf")))
    cfg = ckpt.get("cfg", {}) or {}
    extra = ckpt.get("extra", {}) or {}
    return epoch, best, cfg, extra
