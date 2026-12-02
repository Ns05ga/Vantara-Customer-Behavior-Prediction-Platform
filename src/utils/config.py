from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str = "config/config.yaml") -> dict[str, Any]:
    """Load YAML configuration file."""
    with open(Path(config_path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)