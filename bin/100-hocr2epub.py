#!/usr/bin/env python3

import glob
import os
import re
import shutil
import subprocess
import sys
import zipfile
import shlex
from datetime import datetime
from pathlib import Path

# also import files from parent dir
sys.path.insert(0, f"{os.path.dirname(os.path.dirname(__file__))}/src")

# prefer to import files from workdir
sys.path.insert(0, f"{os.getcwd()}/src")

from epub_fxl_scanner.shared import (
    load_config,
    get_page_num,
)


src = Path("090-ocr")

# write EPUB file
# dst = Path(Path(__file__).stem + ".epub")

# write unpacked EPUB files to workdir
dst = Path(".")


config = load_config()


if dst != Path(".") and dst.exists():
    print(f"error: output exists: {dst}")
    sys.exit(1)


# downscale to 300 dpi
# 600 dpi -> 300 dpi: 90 MB -> 60 MB
scale = 300 / config.scan_resolution


hocr_to_epub_fxl = "hocr-to-epub-fxl"

# TODO dont commit
if 1:
    hocr_to_epub_fxl = "/home/user/src/archive-hocr-tools/bin/hocr-to-epub-fxl"

args = [
    hocr_to_epub_fxl,
    "--output", str(dst),
]

if dst == Path("."):
    args.append("--output-unpacked")


def git_modified():
    return subprocess.check_output(
        ["git", "show", "-s", "--format=%cI", "HEAD"],
        text=True,
    ).strip()


def stat_modified(path):
    ts = Path(path).stat().st_mtime
    dt = datetime.fromtimestamp(ts).astimezone()
    return dt.isoformat(timespec="seconds")


doc_modified = max(
    git_modified(),
    stat_modified(src),
)


args += [
    "--scale", str(scale),
    "--image-format", config.epub_image_format,

    # TODO pass epub_images_directory_path to hocr-to-epub-fxl
    # currently this is hard-coded as
    # img_path = f"OEBPS/images/{page_base}.{image_format}"
    # "--images-directory-path", config.epub_images_directory_path,

    "--text-format", config.epub_text_format,
    # TODO? move these config items to 000-config.py
    "--doc-modified", doc_modified,
]


for option, name in (
    ("--doc-title", "title"),
    ("--doc-subtitle", "subtitle"),
    ("--doc-subject", "subject"),
    ("--doc-date", "date"),
    ("--doc-edition", "edition"),
    ("--doc-extent", "extent"),
    ("--doc-author", "author"),
    ("--doc-introducer", "introducer"),
    ("--doc-contributor", "contributor"),
    ("--doc-translator", "translator"),
    ("--doc-publisher", "publisher"),
    ("--doc-language", "language"),
    ("--doc-isbn", "isbn"),
    ("--doc-cover-image", "cover_image"),
    ("--doc-description", "description"),
    ("--canonical-url-base", "canonical_url_base"),
):
    value = getattr(config, name, None)
    if value is not None:
        args.extend([option, str(value)])

if config.color_pages:
    args.extend(["--color-image-pages", ",".join(map(str, config.color_pages))])


print(">", shlex.join(args + sys.argv[1:]) + f" {src}/*.hocr")


hocr_files = list(src.glob("*.hocr"))

hocr_files.sort()

subprocess.run(
    args + sys.argv[1:] + hocr_files,
    check=True,
)


if dst == Path("."):
    print("done ./index.xhtml")
    sys.exit(0)


print(f"done {dst}")


# extract the EPUB content files

# rm -rf $dst.unzip
unzip_dir = Path(str(dst) + ".unzip")
shutil.rmtree(unzip_dir, ignore_errors=True)
unzip_dir.mkdir()


# unzip -q ../$dst
with zipfile.ZipFile(dst) as z:
    z.extractall(unzip_dir)


print(f"done {unzip_dir}/index.html")
