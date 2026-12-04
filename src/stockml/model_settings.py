"""Your saved model settings (made on the Models page): data/model_settings.yaml.

Only values that differ from the defaults are stored, per model::

    master:
      d_model: 32
      train: {batch_size: 2}

The Train page lays these over the chosen config file's ``models`` section, so the Models
page settings win. A config file saved from the Train page contains the merged values, so
``python -m stockml.run --config <file>`` reproduces the run without this file.
"""

from __future__ import annotations

from pathlib import Path

import yaml

PATH = Path("data/model_settings.yaml")
HEADER = ("# Model settings saved from the Models page. Only values that differ from the defaults.\n"
          "# The Train page applies them on top of the chosen config file.\n")


def load(path: Path = PATH) -> dict[str, dict]:
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {m: dict(v or {}) for m, v in raw.items()}


def save(settings: dict[str, dict], path: Path = PATH) -> None:
    settings = {m: v for m, v in settings.items() if v}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + (yaml.safe_dump(_plain(settings), sort_keys=False, default_flow_style=None)
                              if settings else ""), encoding="utf-8")


def merge(base: dict | None, saved: dict | None) -> dict:
    """One model's parameters: ``saved`` over ``base``; the ``train`` overrides are merged too."""
    out = dict(base or {})
    for key, value in (saved or {}).items():
        out[key] = {**(out.get(key) or {}), **value} if key == "train" else value
    return out


def apply(models: dict[str, dict], settings: dict[str, dict] | None = None) -> dict[str, dict]:
    settings = load() if settings is None else settings
    return {m: merge(params, settings.get(m)) for m, params in models.items()}


def _plain(value):
    """Tuples -> lists, so the YAML has no Python tags."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value
