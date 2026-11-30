import argparse
from pathlib import Path


def get_yaml_file() -> Path:
    parser = argparse.ArgumentParser(description="LWFM Experiment Runner")

    parser.add_argument(
        "--config", required=True, help="Path to experiment YAML config"
    )

    args = parser.parse_args()

    yaml = args.config

    return Path.cwd().parent / yaml
