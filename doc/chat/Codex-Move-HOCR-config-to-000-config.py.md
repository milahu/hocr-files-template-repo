# Move hOCR config to 000-config.py

> move all config values from todo_args in bin/100-hocr2epub.py to 000-config.py
>
> use simple variable names, for example instead of "doc_title" just use "title"
>
> rationale: all config values should be stored in 000-config.py, for a clear separation of code (bin/100-hocr2epub.py) and data (000-config.py), so code files like bin/100-hocr2epub.py are read-only for end users

<details><summary>4 previous messages</summary>

> I’ll check how the converter loads `000-config.py`, then move the `todo_args` settings there and verify that the converter still receives the same values.
>
> <details><summary>Explored 2 files, 7 searches, 3 lists, ran 2 commands</summary>
>
> - Ran `git status --short; rg --files --hidden -g 'AGENTS.md' -g '*config.py' -g '*hocr2epub*'; rg -n 'todo_args|config|doc_title' bin/100-hocr2epub.py 000-config.py`
>
> - Ran `ls -a; cat bin/100-hocr2epub.py; tail -100 000-config.py; rg -n 'def load_config|100-hocr2epub|doc_title' bin README* -g '*.py' -g '*.md'`
>
> <details><summary>Explored 2 files, 7 searches, 3 lists</summary>
>
> - Searched for `def load_config|100-hocr2epub|doc_title` in `src`
> - Listed files in `100-hocr2epub.py`
> - Read `./doc/todo-centralize-all-config.txt`
> - Listed files in `.agents`
> - Read `./src/epub_fxl_scanner/shared.py`
> - Searched for `100-hocr2epub|--doc-title`
> - Listed files in `hocr-to-epub-fxl`
> - Searched for `doc-cover-image|doc-title|color-image-pages|doc-author|canonical-url-base` in `hocr-to-epub-fxl`
> - Searched for `^(title|subtitle|subject|date|edition|extent|author|introducer|contributor|translator|publisher|language|isbn|cover_image|canonical_url_base|description|color_image_pages)\s*=` in `000-config.py`
> - Searched for `AGENTS.md` in `..`
> - Searched for `args.doc_cover_image|args.color_image_pages|args.canonical_url_base` in `hocr-to-epub-fxl`
> - Searched for `^num_pages` in `000-config.py`
>
> </details>
>
> </details>
>
> `todo_args` is currently unused. I’ll move its values to `000-config.py` as editable examples and have the converter read any settings you enable there. That keeps the placeholder cover path and URL from being passed automatically.
>
> <details><summary>Explored a file, a search, ran 4 commands</summary>
>
> - Ran `python3 - <<'PY'
> from pathlib import Path
>
> script = Path("bin/100-hocr2epub.py")
> source = script.read_text()
> start = source.index("todo_args = [")
> end = source.index('\n\n\nprint(">"', start)
> fields = [
>     "title", "subtitle", "subject", "date", "edition", "extent", "author",
>     "introducer", "contributor", "translator", "publisher", "language",
>     "isbn", "cover_image", "description",
> ]
> options = {f"--doc-{field.replace('_', '-')}": field for field in fields}
> options["--color-image-pages"] = "color_image_pages"
> options["--canonical-url-base"] = "canonical_url_base"
> replacement = "for option, name in (\n"
> for option, name in options.items():
>     replacement += f'    ("{option}", "{name}"),\n'
> replacement += """):
>     value = getattr(config, name, None)
>     if value is not None:
>         args.extend([option, str(value)])
> """
> script.write_text(source[:start] + replacement.rstrip() + source[end:])
>
> with Path("000-config.py").open("a") as config:
>     config.write('''
>
>
> # Config for 100-hocr2epub.py
> # Uncomment and edit the settings for your book. CLI options can override them.
>
> # title = ""
> # subtitle = ""
> # subject = ""
> # date = "2025"
> # edition = "1"
> # extent = "123 pages"
> # color_image_pages = "124,125"
> # author = ""
> # introducer = ""
> # contributor = ""
> # translator = ""
> # publisher = ""
> # language = "de"  # German
> # language = "en"  # English
> # isbn = "0000000000000"
> # cover_image = "075-level/999.tiff"
> # canonical_url_base = "https://TODO_REPO_OWNER_USERNAME.github.io/TODO_REPO_NAME/"
> # description = """
> # """
> ''')
> PY
> git diff --check`
>
> - Ran `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 - <<'PY'
> from pathlib import Path
> from unittest.mock import patch
> import os
> import runpy
> import tempfile
>
> root = Path.cwd()
> script = root / "bin/100-hocr2epub.py"
> template = (root / "000-config.py").read_text()
> for settings in ("", '\ntitle = "Test Book"\nedition = 2\ncover_image = "cover.tiff"\n'):
>     with tempfile.TemporaryDirectory() as tmp:
>         os.chdir(tmp)
>         try:
>             Path("000-config.py").write_text(template + settings)
>             Path("090-ocr").mkdir()
>             Path("090-ocr/001.hocr").touch()
>             with patch("sys.argv", [str(script), "--doc-title", "CLI title"]), patch(
>                 "subprocess.check_output", return_value="2000-01-01T00:00:00+00:00"
>             ), patch("subprocess.run") as run:
>                 try:
>                     runpy.run_path(str(script), run_name="__main__")
>                 except SystemExit as exc:
>                     assert exc.code == 0
>                 args = run.call_args.args[0]
>                 assert args[-3:] == ["--doc-title", "CLI title", Path("090-ocr/001.hocr")]
>                 if settings:
>                     assert args[args.index("--doc-title") + 1] == "Test Book"
>                     assert args[args.index("--doc-edition") + 1] == "2"
>                     assert args[args.index("--doc-cover-image") + 1] == "cover.tiff"
>                 else:
>                     assert args.count("--doc-title") == 1
>                     assert "--doc-cover-image" not in args
>         finally:
>             os.chdir(root)
> PY`
>
> <details><summary>Explored a file, a search</summary>
>
> - Searched for `cv2|^import|^from` in `000-config.py`
> - Read `./src/epub_fxl_scanner/shared.py`
>
> </details>
>
> - Ran `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" python3 - <<'PY'
> from pathlib import Path
> from unittest.mock import patch
> from types import SimpleNamespace
> import os, runpy, tempfile
>
> script = Path("bin/100-hocr2epub.py").resolve()
> template = Path("000-config.py").read_text()
> with tempfile.TemporaryDirectory() as tmp:
>     os.chdir(tmp)
>     Path("090-ocr").mkdir()
>     page = Path("090-ocr/001.hocr")
>     page.touch()
>     for settings in ("", '\ntitle = "Test Book"\nedition = 2\ncover_image = "cover.tiff"\n'):
>         Path("000-config.py").write_text(template + settings)
>         cv2 = SimpleNamespace(IMWRITE_TIFF_COMPRESSION=259, IMWRITE_TIFF_COMPRESSION_ADOBE_DEFLATE=8)
>         with patch.dict("sys.modules", {"cv2": cv2}), patch(
>             "sys.argv", [str(script), "--doc-title", "CLI title"]
>         ), patch("subprocess.check_output", return_value="2000-01-01T00:00:00+00:00"), patch(
>             "subprocess.run"
>         ) as run:
>             try:
>                 runpy.run_path(str(script), run_name="__main__")
>             except SystemExit as exc:
>                 assert exc.code == 0
>             args = run.call_args.args[0]
>             assert args[-3:] == ["--doc-title", "CLI title", page]
>             if settings:
>                 assert args[args.index("--doc-title") + 1] == "Test Book"
>                 assert args[args.index("--doc-edition") + 1] == "2"
>                 assert args[args.index("--doc-cover-image") + 1] == "cover.tiff"
>             else:
>                 assert args.count("--doc-title") == 1
>                 assert "--doc-cover-image" not in args
> PY
> git diff --check
> git diff --stat`
>
> - Ran `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 - <<'PY'
> from pathlib import Path
> from unittest.mock import patch
> from types import SimpleNamespace
> import runpy
>
> script = "bin/100-hocr2epub.py"
> compile(Path("000-config.py").read_text(), "000-config.py", "exec")
> for settings in ({}, {"title": "Test Book", "edition": 2, "cover_image": "cover.tiff"}):
>     config = SimpleNamespace(scan_resolution=600, **settings)
>     page = Path("090-ocr/001.hocr")
>     with patch("epub_fxl_scanner.shared.load_config", return_value=config), patch(
>         "sys.argv", [script, "--doc-title", "CLI title"]
>     ), patch("subprocess.check_output", return_value="2000-01-01T00:00:00+00:00"), patch(
>         "pathlib.Path.stat"
>     ) as stat, patch("pathlib.Path.glob", return_value=[page]), patch("subprocess.run") as run:
>         stat.return_value.st_mtime = 0
>         try:
>             runpy.run_path(script, run_name="__main__")
>         except SystemExit as exc:
>             assert exc.code == 0
>         args = run.call_args.args[0]
>         assert args[-3:] == ["--doc-title", "CLI title", page]
>         if settings:
>             assert args[args.index("--doc-title") + 1] == "Test Book"
>             assert args[args.index("--doc-edition") + 1] == "2"
>             assert args[args.index("--doc-cover-image") + 1] == "cover.tiff"
>         else:
>             assert args.count("--doc-title") == 1
>             assert "--doc-cover-image" not in args
> PY
> git diff --check`
>
> </details>
</details>

Moved all `todo_args` settings into [000-config.py](./000-config.py) using simple names such as `title`, `author`, and `cover_image`. The settings are commented examples because `todo_args` was unused. Uncomment and edit them to configure a book.

Verified with a mocked converter that enabled settings become command-line arguments and that explicit CLI options are passed last. A full EPUB conversion was not run.
