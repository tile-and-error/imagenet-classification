import tempfile
from pathlib import Path

import pytest
import yaml

from lwfm.core.yamlutil import load_yaml_config

# Tests for the YAML Config


# Load Valid YAML
def test_valid_yaml() -> None:
    yaml = "configs/experiments/smoke.yaml"
    yaml_path = Path.cwd().parent / yaml

    load_yaml_config(yaml_path)


# Missing Config File
def test_missing_config_file() -> None:
    with pytest.raises(ValueError, match=r"empty YAML"):
        load_yaml_config("")


# Invalid YAML Syntax
def test_invalid_yaml_1() -> None:
    with (
        pytest.raises(yaml.YAMLError),
        tempfile.NamedTemporaryFile(mode="w+", suffix=".yaml", encoding="utf-8") as tmp,
    ):
        tmp.write("parent:\n\tchild:value")
        load_yaml_config(tmp.name)


def test_invalid_yaml_2() -> None:
    with (
        pytest.raises(yaml.YAMLError),
        tempfile.NamedTemporaryFile(mode="w+", suffix=".yaml", encoding="utf-8") as tmp,
    ):
        tmp.write("parent:\n child: 1\n  child: 2")
        load_yaml_config(tmp.name)


def test_invalid_yaml_3() -> None:
    with (
        pytest.raises(yaml.YAMLError),
        tempfile.NamedTemporaryFile(mode="w+", suffix=".yaml", encoding="utf-8") as tmp,
    ):
        tmp.write("message: error: test")
        load_yaml_config(tmp.name)


def test_invalid_yaml_4() -> None:
    with (
        pytest.raises(yaml.YAMLError),
        tempfile.NamedTemporaryFile(mode="w+", suffix=".yaml", encoding="utf-8") as tmp,
    ):
        tmp.write("items: [1, 2")
        load_yaml_config(tmp.name)


# Empty YAML
def test_empty_yaml() -> None:
    with (
        pytest.raises(ValueError, match=r"empty YAML"),
        tempfile.NamedTemporaryFile(mode="w+", suffix=".yaml", encoding="utf-8") as tmp,
    ):
        load_yaml_config(Path(tmp.name))


# Missing required top-level name
# Missing seed
# Missing model config
