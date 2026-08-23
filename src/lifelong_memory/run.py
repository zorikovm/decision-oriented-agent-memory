import argparse
from pathlib import Path

import yaml


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    print(f"Loaded experiment config: {config['experiment']['name']}")
    print("Scaffold only: implement the frozen protocol before running experiments.")


if __name__ == "__main__":
    main()

