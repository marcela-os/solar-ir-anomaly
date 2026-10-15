"""Download and extract the InfraredSolarModules dataset (Raptor Maps, MIT license).

The dataset ships as a single zip with 20 000 infrared images of PV modules
and a metadata file. After extraction the target directory contains
`images/` and `module_metadata.json`. Running the download twice is safe:
if the data is already present, nothing is downloaded again.
"""

from pathlib import Path

import urllib.request
import zipfile
import shutil


DATASET_URL = "https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/master/2020-02-14_InfraredSolarModules.zip"

def download_dataset(dest_dir):
    """Downloads and unpacks data to dest_dir."""
    dest_dir = Path(dest_dir)
    if (dest_dir / "images").exists() and (dest_dir / "module_metadata.json").exists():
        print("Data already exists.")
        return dest_dir

    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / "dataset.zip"
    urllib.request.urlretrieve(DATASET_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)
    shutil.move(dest_dir / "InfraredSolarModules" / "images", dest_dir / "images")
    shutil.move(dest_dir / "InfraredSolarModules" / "module_metadata.json", dest_dir / "module_metadata.json")
    shutil.rmtree(dest_dir / "InfraredSolarModules")
    shutil.rmtree(dest_dir / "__MACOSX")
    zip_path.unlink()

    return dest_dir
