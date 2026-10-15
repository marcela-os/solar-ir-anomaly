"""Download the InfraredSolarModules dataset into data/raw/ (run from the repo root)."""

from pathlib import Path

from solar_ir.data.download import download_dataset

if __name__ == '__main__':
    download_dataset(Path("data/raw"))
