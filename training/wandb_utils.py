import os
from typing import Dict, Any, Optional

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False


# --------------------------------------------------
# Internal State
# --------------------------------------------------

_WANDB_ACTIVE = False


# --------------------------------------------------
# Initialization
# --------------------------------------------------

def init_wandb(cfg: Dict[str, Any]) -> None:
    """
    Initialize wandb if enabled in config.

    Expected cfg structure:
    cfg["wandb"] = {
        "project": str,
        "entity": Optional[str],
        "name": Optional[str],
        "mode": "online" | "offline" | "disabled"
    }
    """

    global _WANDB_ACTIVE

    if not _WANDB_AVAILABLE:
        print("wandb not installed — running without logging.")
        _WANDB_ACTIVE = False
        return

    wandb_cfg = cfg.get("wandb", {})

    mode = wandb_cfg.get("mode", "online")

    if mode == "disabled":
        _WANDB_ACTIVE = False
        return

    os.environ["WANDB_MODE"] = mode  # supports offline

    wandb.init(
        project=wandb_cfg.get("project", "pde-project"),
        entity=wandb_cfg.get("entity", None),
        name=wandb_cfg.get("name", None),
        config=cfg,
        resume="allow"
    )

    _WANDB_ACTIVE = True


# --------------------------------------------------
# Logging
# --------------------------------------------------

def log_metrics(metrics: Dict[str, Any]) -> None:
    """
    Log a dictionary of scalar metrics.
    Safe to call even if wandb disabled.
    """
    if _WANDB_ACTIVE:
        wandb.log(metrics)


def watch_model(model, log: str = "gradients", log_freq: int = 100) -> None:
    """
    Optional model watching (gradients/parameters).
    """
    if _WANDB_ACTIVE:
        wandb.watch(model, log=log, log_freq=log_freq)


# --------------------------------------------------
# Finish
# --------------------------------------------------

def finish() -> None:
    """
    Cleanly close wandb run.
    """
    global _WANDB_ACTIVE

    if _WANDB_ACTIVE:
        wandb.finish()
        _WANDB_ACTIVE = False
