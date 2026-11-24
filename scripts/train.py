"""Run training from YAML (run from the repo root)."""

import argparse

from solar_ir.config import load_config
from solar_ir.training.train import run_training

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the model with the given YAML config.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    run_training(config)
