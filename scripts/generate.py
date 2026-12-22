"""Render a SLURM sbatch file from a Jinja template.

Usage:
    python scripts/generate.py SYSTEM LARGEPATH MODE DEVICE USER TIMESTAMP FILE

    SYSTEM     cluster prefix of the template and defaults files, e.g. dcs
    LARGEPATH  repo root on the cluster
    MODE       default: FILE is the experiment YAML; job settings come from
                 lwfm/integrations/slurm/defaults/<SYSTEM>_<DEVICE>.yaml
               custom: FILE is a YAML of job settings (id, partition, ...)
    DEVICE     cpu, cpu_multi, gpu, gecko, eagle or falcon

Example:
    python scripts/generate.py dcs /large default gecko alice 20261130-120000 \\
        /large/configs/experiments/alice/smoke.yaml

    writes /large/configs/slurmjobs/alice_20261130-120000.sbatch from
    templates/dcs_gpu.j2 with the settings in defaults/dcs_gecko.yaml.
"""

import sys
from pathlib import Path

import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape

# Map defaults to their standard templates
NAME_MAP = {
    "cpu": "cpu",
    "cpu_multi": "cpu_multi",
    "gpu": "gpu",
    "gecko": "gpu",
    "eagle": "gpu",
    "falcon": "gpu",
}

# Get Jinja Templates
largepath = sys.argv[2]
slurm_path = Path(largepath) / "lwfm/integrations/slurm"
template_path = slurm_path / "templates"
env = Environment(
    loader=FileSystemLoader(template_path), autoescape=select_autoescape()
)

# Load script arguments
system = sys.argv[1]
mode = sys.argv[3]  # "default" or "custom"
device = sys.argv[4]  # "cpu"

username = sys.argv[5]
timestamp = sys.argv[6]

if device not in NAME_MAP:
    raise ValueError(f"Not a valid device: {device}")

# Get Template, e.g. dcs_gpu.j2 for gecko
template = env.get_template(f"{system}_{NAME_MAP[device]}.j2")

if mode == "default":
    # Use a default template
    experiment_file = sys.argv[7]

    # Per-device defaults, e.g. dcs_gecko.yaml
    yaml_file = slurm_path / f"defaults/{system}_{device}.yaml"
    yaml_text = yaml_file.read_text(encoding="utf-8")
    context_data = yaml.safe_load(yaml_text) or {}

    context_data["experiment"] = experiment_file

else:
    # Use a custom template
    yaml_file = sys.argv[7]

    yaml_text = Path(yaml_file).read_text(encoding="utf-8")
    context_data = yaml.safe_load(yaml_text) or {}

context_data["largepath"] = largepath
context_data["id"] = f"{context_data['id']}_{username}_{timestamp}"

# Create new sbatch file
output = template.render(**context_data)

file_name = f"configs/slurmjobs/{username}_{timestamp}.sbatch"
result_file = Path(largepath) / file_name

result_file.parent.mkdir(parents=True, exist_ok=True)
result_file.write_text(output, encoding="utf-8")
