from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")
    config["_config_path"] = str(config_path)
    return config


def with_overrides(
    config: dict[str, Any],
    *,
    held_out: str | None = None,
    run_id: str | None = None,
    batch_size: int | str | None = None,
) -> dict[str, Any]:
    updated = copy.deepcopy(config)
    if held_out is not None:
        updated["data"]["held_out"] = held_out
    if run_id is not None:
        updated["run"]["id"] = run_id
    if batch_size is not None:
        updated["training"]["batch_size"] = batch_size
    return updated


def dump_json(data: Any, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(output)

