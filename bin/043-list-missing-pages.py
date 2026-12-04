#!/usr/bin/env python3

import os
import sys
import argparse
from pathlib import Path

# also import files from parent dir
sys.path.insert(0, f"{os.path.dirname(os.path.dirname(__file__))}/src")

# prefer to import files from workdir
sys.path.insert(0, f"{os.getcwd()}/src")

from epub_fxl_scanner.shared import (
    load_config,
    compress_paths,
)

src = Path("040-scan-pages")


def main():
    global src

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "src",
        nargs="?",
        type=Path,
        default=src,
        help=f"source directory (default: {src})",
    )
    args = parser.parse_args()

    config = load_config()
    src = args.src

    if not src.is_dir():
        parser.error(f"not a directory: {src}")

    # Keep this in sync with the scan-images script.
    max_num_pages = int(max(
        config.num_pages + 100,
        config.num_pages * 1.2,
    ))
    page_num_width = len(str(max_num_pages))
    page_num_fmt = f"%0{page_num_width}d"

    expected = [
        src / f"{page_num_fmt % page_num}.{config.scan_format}"
        for page_num in range(1, config.num_pages + 1)
    ]

    missing = [path for path in expected if not path.exists()]

    if not missing:
        print(
            f"all {config.num_pages} expected files are present "
            f"in {src}"
        )
        return

    print(
        f"missing {len(missing)} of {config.num_pages} expected files:"
    )
    print(compress_paths(missing))


if __name__ == "__main__":
    main()
