"""
Helper for importing modules from strings
"""

import importlib
import importlib.util
from typing import Any


def get_cls_from_module_str(module_str: str) -> Any:
    """Dynamically import and return an attribute/class from a dotted module path."""
    if not isinstance(module_str, str) or not module_str.strip():
        raise ValueError("module_str must be a non-empty string")

    parts = module_str.strip().split(".")
    if len(parts) < 2 or any(not part for part in parts):
        raise ValueError(f"Invalid module string format: {module_str}")

    cls_name = parts[-1]
    module_path = ".".join(parts[:-1])
    try:
        mod = importlib.import_module(module_path)
        return getattr(mod, cls_name)
    except ImportError as e:
        raise ImportError(f"Failed to import module '{module_path}': {e}") from e
    except AttributeError as e:
        raise AttributeError(
            f"Class '{cls_name}' not found in module '{module_path}': {e}"
        ) from e


def is_module_available(module_path: str) -> bool:
    """Return True if ``module_path`` can be imported without raising."""
    if not isinstance(module_path, str) or not module_path.strip():
        return False
    try:
        return importlib.util.find_spec(module_path.strip()) is not None
    except (ImportError, ValueError):
        return False
