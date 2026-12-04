#!/usr/bin/env python3

import os
import sys
import argparse
import json
import re
import shlex
import subprocess
import time
from datetime import datetime
from pathlib import Path

# also import files from parent dir
sys.path.insert(0, f"{os.path.dirname(os.path.dirname(__file__))}/src")

# prefer to import files from workdir
sys.path.insert(0, f"{os.getcwd()}/src")

from epub_fxl_scanner.shared import (
    load_config,
    get_image_viewer_argstr,
)


SCAN_CONFIG_KEYS = (
    "page_width_mm",
    "page_height_mm",
    "unbinded_page_width_mm",
    "unbinded_page_width_front_top_mm",
    "unbinded_page_width_front_bottom_mm",
    "unbinded_page_width_back_top_mm",
    "unbinded_page_width_back_bottom_mm",
    "scan_mode",
    "scan_source",
    "scan_top_edge",
    "max_scan_width_mm",
    "max_scan_height_mm",
    "scan_width_mm",
    "scan_height_mm",
    "scan_margin_mm",
    "margined_scan_width_mm",
    "margined_scan_height_mm",
    "scan_resolution",
    "scan_format",
    "page_num_width",
)


def read_usb_attribute(device, attribute):
    try:
        return (device / attribute).read_text(encoding="utf-8").strip() or None
    except (OSError, UnicodeError):
        return None


def find_scanner_usb_device(scanner_name, usb_devices):
    brother = re.fullmatch(r"brother5:bus([0-9]+);dev([0-9]+)", scanner_name)
    libusb = re.fullmatch(r"[^:]+:libusb:([0-9]+):([0-9]+)", scanner_name)
    if not (brother or libusb):
        return None

    bus, number = map(int, (brother or libusb).groups())
    matches = []
    for device in usb_devices.glob(f"{bus}-*"):
        if brother:
            # brscan5 uses libusb's port number, the last hop in the sysfs path.
            # Devices on different hubs can share that number.
            if not re.fullmatch(rf"{bus}-(?:[0-9]+\.)*{number}", device.name):
                continue
            if read_usb_attribute(device, "idVendor") != "04f9":
                continue
        elif read_usb_attribute(device, "devnum") != str(number):
            continue
        matches.append(device)

    return matches[0] if len(matches) == 1 else None


def get_scanner_usb_metadata(scanner_name, usb_devices=Path("/sys/bus/usb/devices")):
    device = find_scanner_usb_device(scanner_name, usb_devices)
    metadata = {
        "scanner_manufacturer": None,
        "scanner_model": None,
        "scanner_usb_id": None,
        "scanner_serial": None,
    }
    if device is not None:
        vendor = read_usb_attribute(device, "idVendor")
        product = read_usb_attribute(device, "idProduct")
        metadata.update(
            scanner_manufacturer=read_usb_attribute(device, "manufacturer"),
            scanner_model=read_usb_attribute(device, "product"),
            scanner_usb_id=f"{vendor}:{product}" if vendor and product else None,
            scanner_serial=read_usb_attribute(device, "serial"),
        )
    return metadata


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

    metadata = {
        key: getattr(config, key)
        for key in SCAN_CONFIG_KEYS
        if hasattr(config, key)
    }
    metadata.update(get_scanner_usb_metadata(args.scanner_name))
    metadata.update(
        first_page=args.first_page,
        cmd=cmd,
        returncode=None,
    )

    t1 = time.time()

    print("+", shlex.join(cmd))
    try:
        proc = subprocess.run(cmd)
        metadata["returncode"] = proc.returncode
    finally:
        scanned_files = sorted(batch.glob(f"*.{config.scan_format}"))
        metadata["scanned_file_count"] = len(scanned_files)
        (batch / "config.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )

    print("-" * 80)

    if proc.returncode != 0:
        print(f"scanimage failed with returncode {proc.returncode}")

    print(f"scanned {len(scanned_files)} pages in {int(time.time() - t1)} seconds")

    if scanned_files:
        print("view scanned files:")
        print(f"  {get_image_viewer_argstr(scanned_files, config)}")

    print(f"done {batch}")


if __name__ == "__main__":
    main()
