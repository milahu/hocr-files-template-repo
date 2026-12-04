#!/usr/bin/env python3

import os
import sys
import subprocess
from pathlib import Path

# also import files from parent dir
sys.path.insert(0, f"{os.path.dirname(os.path.dirname(__file__))}/src")

# prefer to import files from workdir
sys.path.insert(0, f"{os.getcwd()}/src")

from epub_fxl_scanner.shared import (
    load_config,
)

config = load_config()

# Input text file
txt_file = Path("0683-lightness.txt")

# Directory containing the images
src = Path("065-remove-page-borders")
src = Path("0662-restore-page-size")

# Read filenames from the second column
image_files = []

with txt_file.open("r", encoding="utf-8") as f:
    for line in f:
        parts = line.split()
        if len(parts) >= 2:
            filename = parts[1]
            image_files.append(src / filename)

# Open all images
subprocess.run([config.image_viewer, *map(str, image_files)])
