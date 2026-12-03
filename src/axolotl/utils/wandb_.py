"""Module for wandb utilities"""

import os

from axolotl.utils.dict import DictDefault


def setup_wandb_env_vars(cfg: DictDefault) -> None:
    """Populate Weights & Biases environment variables from config."""
    for key in cfg.keys():
        if key.startswith("wandb_"):
            value = cfg.get(key, "")
            if isinstance(value, str) and value:
                os.environ[key.upper()] = value

    # Enable wandb if project name is present
    if cfg.wandb_project:
        cfg.use_wandb = True
