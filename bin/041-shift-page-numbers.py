#!/usr/bin/env python3

import shutil
import os
import sys
from pathlib import Path

# also import files from parent dir
sys.path.insert(0, f"{os.path.dirname(os.path.dirname(__file__))}/src")

# prefer to import files from workdir
sys.path.insert(0, f"{os.getcwd()}/src")

from epub_fxl_scanner.shared import (
    load_config,
    get_page_num,
    filename_of_page,
)


src = Path("040-scan-pages")


def shift_page_number(page_num, page_delta, config):
    page0a = filename_of_page(page_num, config)

    new_page_num = page_num + page_delta
    page0b = filename_of_page(new_page_num, config)

    a = src.joinpath(page0a)
    b = src.joinpath(page0b)

    if not a.exists():
        return

    if b.exists():
        print(f"FIXME collision: mv {str(a)!r} {str(b)!r}")
        sys.exit(1)

    print(f"renaming {str(a)!r} -> {str(b)!r}")
    shutil.move(a, b)


def main():
    if len(sys.argv) < 2:
        print("usage:")
        print(f"  {sys.argv[0]} -5")
        print(f"  {sys.argv[0]} +5")
        sys.exit(1)

    page_delta = int(sys.argv[1])

    print(f"page_delta: {page_delta!r}")

    config = load_config()

    max_page_num = 0
    for path in src.glob(f"*.{config.scan_format}"):
        page_num = get_page_num(path)
        if page_num > max_page_num:
            max_page_num = page_num

    if page_delta < 0:
        # decrease page numbers
        start, end, step = 1, max_page_num + 1, +1
    else:
        # increase page numbers: loop in reverse order
        start, end, step = max_page_num, 0, -1

    for page_num in range(start, end, step):
        shift_page_number(page_num, page_delta, config)


if __name__ == "__main__":
    main()
