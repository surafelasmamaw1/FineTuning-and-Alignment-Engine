"""Module for trackio utilities"""

import os

from axolotl.utils.dict import DictDefault


def setup_trackio_env_vars(cfg: DictDefault) -> None:
    """Populate Trackio environment variables from config."""
    for key in cfg.keys():
        if key.startswith("trackio_"):
            value = cfg.get(key, "")
            if isinstance(value, str) and value:
                os.environ[key.upper()] = value

    if cfg.trackio_project_name:
        cfg.use_trackio = True
