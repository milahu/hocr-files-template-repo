#!/usr/bin/env python3

import argparse
import shlex
import subprocess
import time
from datetime import datetime
from pathlib import Path

from _shared import (
    load_config,
    get_image_viewer_argstr,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "scanner_name",
        help=(
            "your scanner name from 'scanimage -L'."
            " example: 'brother5:bus1;dev4'"
        )
    )
    parser.add_argument(
        "first_page",
        type=int,
        help=(
            "the first page number of this batch of pages."
            " most books start with page number 1."
        )
    )
    args = parser.parse_args()

    assert args.scanner_name.strip(), "error: empty scanner name"

    config = load_config()

    timestamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%SZ%z")
    batch = Path(f"{Path(__file__).stem}.{timestamp}")
    batch.mkdir()
    print(f"scanning to {batch}")

    page_num_fmt = f"%0{config.page_num_width}d"

    scanimage_scan_format = config.scan_format
    if scanimage_scan_format == "jpg":
        # scanimage expects "jpeg"
        scanimage_scan_format = "jpeg"

    cmd = [
        "scanimage",
        f"--device-name={args.scanner_name}",
        f"--resolution={config.scan_resolution}",
        f"--format={scanimage_scan_format}",
        f"--mode={config.scan_mode}",
        f"--source={config.scan_source}",
        "--MultifeedDetection=yes",
        "--SkipBlankPage=no",
        "--AutoDocumentSize=no",
        "--AutoDeskew=no",
        "-x", str(config.margined_scan_width_mm),
        "-y", str(config.margined_scan_height_mm),
        f"--batch={batch / (page_num_fmt + '.' + config.scan_format)}",
        "--progress",
        "--batch-print",
        f"--batch-start={args.first_page}",
    ]

    args_file = batch / "scanimage-args.txt"
    args_file.write_text(shlex.join(cmd) + "\n")

    t1 = time.time()

    print("+", shlex.join(cmd))
    proc = subprocess.run(cmd)

    print("-" * 80)

    if proc.returncode != 0:
        print(f"scanimage failed with returncode {proc.returncode}")

    scanned_files = sorted(batch.glob(f"*.{config.scan_format}"))
    print(f"scanned {len(scanned_files)} pages in {int(time.time() - t1)} seconds")

    if scanned_files:
        print("view scanned files:")
        print(f"  {get_image_viewer_argstr(scanned_files, config)}")


if __name__ == "__main__":
    main()
