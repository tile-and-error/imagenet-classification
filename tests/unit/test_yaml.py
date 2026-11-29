import pytest
from pathlib import Path
import tempfile
import yaml

from lwfm.core.yaml import load_yaml_config

# Tests for the YAML Config

# Load Valid YAML
def test_valid_yaml():
    yaml = "configs/experiments/smoke.yaml"
    yaml_path = Path.cwd().parent / yaml

    config = load_yaml_config(yaml_path)

# Missing Config File
def test_missing_config_file():
    with pytest.raises(ValueError, match=r"empty YAML"):
            config = load_yaml_config("")

# Invalid YAML Syntax
def test_invalid_yaml_1():
    with pytest.raises(yaml.YAMLError):
            with tempfile.NamedTemporaryFile(mode="w+", suffix=".yaml", encoding="utf-8") as tmp:
                tmp.write("parent:\n\tchild:value")
                config = load_yaml_config(tmp.name)

def test_invalid_yaml_2():
    with pytest.raises(yaml.YAMLError):
            with tempfile.NamedTemporaryFile(mode="w+", suffix=".yaml", encoding="utf-8") as tmp:
                tmp.write("parent:\n child: 1\n  child: 2")
                config = load_yaml_config(tmp.name)    

def test_invalid_yaml_3():
    with pytest.raises(yaml.YAMLError):
            with tempfile.NamedTemporaryFile(mode="w+", suffix=".yaml", encoding="utf-8") as tmp:
                tmp.write("message: error: test")
                config = load_yaml_config(tmp.name)  

def test_invalid_yaml_4():
    with pytest.raises(yaml.YAMLError):
            with tempfile.NamedTemporaryFile(mode="w+", suffix=".yaml", encoding="utf-8") as tmp:
                tmp.write("items: [1, 2")
                config = load_yaml_config(tmp.name)  

# Empty YAML
def test_empty_yaml():
    with pytest.raises(ValueError, match=r"empty YAML"):
        with tempfile.NamedTemporaryFile(mode="w+", suffix=".yaml", encoding="utf-8") as tmp:
            config = load_yaml_config(Path(tmp.name))

# Missing required top-level name
# Missing seed
# Missing model config
