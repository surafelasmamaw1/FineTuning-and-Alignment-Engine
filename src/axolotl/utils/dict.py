"""Module containing the DictDefault class"""

from typing import Any

from addict import Dict


class DictDefault(Dict):
    """
    A Dict that returns None instead of returning empty Dict for missing keys.
    """

    def __missing__(self, key: Any) -> None:
        return None

    def __or__(self, other: Any) -> "DictDefault":
        return DictDefault(super().__ror__(other))

    def __setitem__(self, name: Any, value: Any) -> None:
        # workaround for pickle/unpickle issues and __frozen not being available
        try:
            isFrozen = hasattr(self, "__frozen") and object.__getattribute__(
                self, "__frozen"
            )
        except AttributeError:
            isFrozen = False

        if isFrozen and name not in super().keys():
            raise KeyError(name)
        super(Dict, self).__setitem__(name, value)
        try:
            p = object.__getattribute__(self, "__parent")
            key = object.__getattribute__(self, "__key")
        except AttributeError:
            p = None
            key = None
        if p is not None:
            p[key] = self
            object.__delattr__(self, "__parent")
            object.__delattr__(self, "__key")


def remove_none_values(obj: Any) -> Any:
    """
    Remove null from a dictionary-like obj, list, or tuple.
    These can appear due to Dataset loading causing schema merge.
    See https://github.com/axolotl-ai-cloud/axolotl/pull/2909
    """
    if hasattr(obj, "items"):
        return {k: remove_none_values(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [remove_none_values(elem) for elem in obj]
    if isinstance(obj, tuple):
        return tuple(remove_none_values(elem) for elem in obj)
    return obj


def deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` without mutating inputs."""
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = deep_merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged
