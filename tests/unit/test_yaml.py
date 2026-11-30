from pathlib import Path

import pytest
import yaml

from lwfm.core.yamlutil import load_yaml_config

REPO_ROOT = Path(__file__).parents[2]


def write_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# Load Valid YAML
def test_valid_yaml() -> None:
    load_yaml_config(REPO_ROOT / "configs/experiments/smoke.yaml")


# Missing Config File
def test_missing_config_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_yaml_config(tmp_path / "missing.yaml")


# Invalid YAML Syntax
@pytest.mark.parametrize(
    "text",
    [
        "parent:\n\tchild:value",  # tab indentation
        "parent:\n child: 1\n  child: 2",  # inconsistent indentation
        "message: error: test",  # nested mapping on one line
        "items: [1, 2",  # unclosed flow sequence
    ],
)
def test_invalid_yaml(tmp_path: Path, text: str) -> None:
    with pytest.raises(yaml.YAMLError):
        load_yaml_config(write_yaml(tmp_path, text))


# Empty YAML
def test_empty_yaml(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"empty YAML"):
        load_yaml_config(write_yaml(tmp_path, ""))


# Missing required top-level name
# Missing seed
# Missing model config
