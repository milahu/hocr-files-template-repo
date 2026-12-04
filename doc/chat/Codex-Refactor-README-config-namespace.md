# Refactor README config namespace

> refactor the python script bin/update-readme.py to replace the dict `vars(load_config())` with the namespace `load_config()`

<details><summary>2 previous messages</summary>

> I’ll check how the script uses the config, then switch those accesses to the namespace and verify the README output.
>
> <details><summary>Edited a file, explored a file, a search, a list, ran 3 commands</summary>
>
> - Ran `git status --short; rg --files --hidden -g AGENTS.md -g '*update-readme*'; cat bin/update-readme.py`
>
> - Ran `for f in /AGENTS.md /media/AGENTS.md /media/ZYDFB0M9_24TB/AGENTS.md /media/ZYDFB0M9_24TB/root/AGENTS.md /media/ZYDFB0M9_24TB/root/home/AGENTS.md /media/ZYDFB0M9_24TB/root/home/user/AGENTS.md ../../AGENTS.md ../AGENTS.md AGENTS.md bin/AGENTS.md; do if test -f "$f"; then cat "$f"; fi; done; rg -n 'def load_config|SimpleNamespace|git_repo_mirror_urls|^extent' src config*; rg -n 'update-readme' --glob '*test*'`
>
> <details><summary>Explored a file, a search, a list</summary>
>
> - Read `./src/epub_fxl_scanner/shared.py`
> - Searched for `^(title|extent|description|language|store_url)` in `config.py`
> - Listed files in `readme.md`
>
> </details>
>
> - Wrote `./bin/update-readme.py` (+21 -21)
>
> - Ran `git diff --check
> python3 -B - <<'PY'
> import os
> import runpy
> import subprocess
> import tempfile
> from pathlib import Path
> from unittest.mock import patch
>
> script = Path("bin/update-readme.py").resolve()
> old_source = subprocess.check_output(["git", "show", "HEAD:bin/update-readme.py"], text=True)
> old = {"__file__": str(script), "__name__": "previous_update_readme"}
> exec(compile(old_source, str(script), "exec"), old)
> new = runpy.run_path(str(script))
> with tempfile.TemporaryDirectory() as workdir:
>     os.chdir(workdir)
>     for extra in (
>         "",
>         "git_repo_mirror_urls = []\n",
>         "author = 'Author'\ndate = '2024-01-02'\nsubtitle = 'Subtitle'\n"
>         "description = 'Summary'\nlanguage = 'de'\nisbn = '9780306406157'\n"
>         "store_url = 'https://example.org'\nfront_cover_page = 'cover.jpg'\n"
>         "git_repo_mirror_urls = ['https://example.org/mirror']\n",
>     ):
>         from types import SimpleNamespace
>         fields = {"title": "Book", "extent": "123 pages"}
>         exec(extra, {}, fields)
>         config = SimpleNamespace(**fields)
>         expected = old["readme_sections"](fields)
>         assert new["readme_sections"](config) == expected
>         readme = Path("readme.md")
>         template = "".join(
>             f"<!-- <{tag}> -->\r\nold\r\n<!-- </{tag}> -->\r\n"
>             for tag in ("h1-author-title-year", "description", "store-url", "cover-image", "mirrors-list")
>         ).encode()
>         readme.write_bytes(template)
>         with patch.dict(old["main"].__globals__, load_config=lambda: config):
>             old["main"]()
>         previous = readme.read_bytes()
>         readme.write_bytes(template)
>         with patch.dict(new["main"].__globals__, load_config=lambda: config):
>             new["main"]()
>         assert readme.read_bytes() == previous
> print("README output matches for minimal config, empty mirrors, and populated metadata.")
> PY`
>
> </details>
</details>

Refactored [bin/update-readme.py](./bin/update-readme.py) to pass the `load_config()` namespace directly to `readme_sections()` and read configuration values as attributes.

Verified byte-for-byte identical README output for a minimal config, an empty mirror list, and populated metadata. `git diff --check` passed.

> ok, but all the getattr calls are still too verbose. the script should simpyl assume that all the config attributes exist, because they have been set either by the user in config.py or they have been initialized to "None" by the load_config function

<details><summary>2 previous messages</summary>

> I’ll switch the script to direct attribute access and check which defaults `load_config()` provides.
>
> <details><summary>Edited 2 files, explored 2 files, 4 searches, ran 4 commands</summary>
>
> <details><summary>Explored 3 files, a search</summary>
>
> - Searched for `return config|title|subtitle|introducer|contributor|store_url|front_cover_page|git_repo_mirror_urls|extent` in `shared.py`
> - Read `./bin/update-readme.py`
> - Read `./src/epub_fxl_scanner/shared.py`
> - Read `./src/epub_fxl_scanner/shared.py`
>
> </details>
>
> - Ran `sed -n '270,340p' src/epub_fxl_scanner/shared.py
> rg -n 'config\.(author|title|date|extent|description|language|cover_image|front_cover_page|git_repo_mirror_urls)|hasattr\(config, "(author|title|date|extent|description|language|cover_image|front_cover_page|git_repo_mirror_urls)"' bin src | head -90
> head -45 config.py`
>
> <details><summary>Explored 2 searches</summary>
>
> - Searched for `h1-author|description|mirrors-list|title\s*=` in `readme.md`
> - Searched for `front_cover_page` in `bin`
>
> </details>
>
> - Wrote `./src/epub_fxl_scanner/shared.py` (+27 -2)
>
> - Wrote `./bin/update-readme.py` (+29 -27)
>
> - Ran `git diff --check
> python3 -B - <<'PY'
> from pathlib import Path
> import runpy
> import subprocess
> import sys
> import tempfile
>
> root = Path.cwd()
> script = root / "bin/update-readme.py"
> sys.path.insert(0, str(root / "src"))
> from epub_fxl_scanner.shared import load_config
>
> markers = ("h1-author-title-year", "description", "store-url", "cover-image", "mirrors-list")
> template = "".join(f"<!-- <{tag}> -->\nOriginal\n<!-- </{tag}> -->\n" for tag in markers)
> base_config = (root / "config.py").read_text()
> cases = (
>     (base_config, {}),
>     (base_config + "\ntitle = 'Book'\ngit_repo_mirror_urls = None\n",
>      {"h1-author-title-year": "# Book", "description": "Book"}),
>     (base_config + "\ntitle = 'Book'\nauthor = 'Author'\ndate = '2024-01'\nextent = '30 pages'\n"
>      "cover_image = 'cover.jpg'\nstore_url = 'https://example.org'\ngit_repo_mirror_urls = []\n",
>      {"h1-author-title-year": "# Author - Book (2024)", "description": "- Pages: 30",
>       "store-url": "https://example.org", "cover-image": "![Author - Book (2024)](cover.jpg)",
>       "mirrors-list": ""}),
> )
> with tempfile.TemporaryDirectory() as workdir:
>     workdir = Path(workdir)
>     readme = workdir / "readme.md"
>     for config, expected in cases:
>         (workdir / "config.py").write_text(config)
>         readme.write_text(template)
>         subprocess.run([sys.executable, "-B", str(script)], cwd=workdir, check=True)
>         sections = {match["tag"]: match["body"].strip()
>                     for match in runpy.run_path(str(script))["SECTION"].finditer(readme.read_text())}
>         for tag in markers:
>             if tag in expected:
>                 assert expected[tag] in sections[tag] if expected[tag] else sections[tag] == "", sections
>             else:
>                 assert sections[tag] == "Original", sections
>     (workdir / "config.py").unlink()
>     (workdir / "030-measure-page-size.txt").write_text("title=Legacy\n")
>     readme.write_text(template)
>     subprocess.run([sys.executable, "-B", str(script)], cwd=workdir, check=True)
>     assert "# Legacy" in readme.read_text()
> print("README CLI checks passed for template, minimal, populated, and legacy configurations.")
> PY`
>
> - Ran `git diff --check
> python3 -B - <<'PY'
> from pathlib import Path
> import subprocess
> import sys
> import tempfile
>
> script = Path("bin/update-readme.py").resolve()
> base = "num_pages=30\nscan_top_edge='top'\npage_width_mm=100\npage_height_mm=200\nlowthresh=10\n"
> tags = ("h1-author-title-year", "description", "mirrors-list")
> template = "".join(f"<!-- <{tag}> -->\nOriginal\n<!-- </{tag}> -->\n" for tag in tags)
> with tempfile.TemporaryDirectory() as workdir:
>     config = Path(workdir) / "config.py"
>     readme = Path(workdir) / "readme.md"
>     def update():
>         readme.write_text(template)
>         subprocess.run([sys.executable, "-B", str(script)], cwd=workdir, check=True)
>         return readme.read_text()
>     config.write_text(base)
>     assert update() == template
>     config.write_text(base + "title='Book'\n")
>     output = update()
>     assert "# Book" in output and output.count("Original") == 1
>     config.write_text(base + "title='Book'\nauthor='Author'\ndate='2024'\nextent='30 pages'\ngit_repo_mirror_urls=[]\n")
>     output = update()
>     assert "# Author - Book (2024)" in output and "- Pages: 30" in output and "Original" not in output
>     config.unlink()
>     (Path(workdir) / "030-measure-page-size.txt").write_text("title=Legacy\n")
>     assert "# Legacy" in update()
> print("README CLI checks passed for missing metadata, sparse and populated Python configs, and a legacy config.")
> PY`
>
> <details><summary>Explored a file, a search</summary>
>
> - Read `./src/epub_fxl_scanner/shared.py`
> - Searched for `cv2\.` in `config.py`
>
> </details>
>
> - Ran `git diff --check
> python3 -B - <<'PY'
> from pathlib import Path
> import subprocess
> import sys
> import tempfile
>
> script = Path("bin/update-readme.py").resolve()
> base = "num_pages=30\nscan_top_edge='top'\npage_width_mm=100\npage_height_mm=200\nlowthresh=10\nscan_resolution=300\n"
> tags = ("h1-author-title-year", "description", "mirrors-list")
> template = "".join(f"<!-- <{tag}> -->\nOriginal\n<!-- </{tag}> -->\n" for tag in tags)
> with tempfile.TemporaryDirectory() as workdir:
>     config = Path(workdir) / "config.py"
>     readme = Path(workdir) / "readme.md"
>     def update():
>         readme.write_text(template)
>         subprocess.run([sys.executable, "-B", str(script)], cwd=workdir, check=True)
>         return readme.read_text()
>     config.write_text(base)
>     assert update() == template
>     config.write_text(base + "title='Book'\n")
>     output = update()
>     assert "# Book" in output and output.count("Original") == 1
>     config.write_text(base + "title='Book'\nauthor='Author'\ndate='2024'\nextent='30 pages'\ngit_repo_mirror_urls=[]\n")
>     output = update()
>     assert "# Author - Book (2024)" in output and "- Pages: 30" in output and "Original" not in output
>     config.unlink()
>     (Path(workdir) / "030-measure-page-size.txt").write_text("title=Legacy\n")
>     assert "# Legacy" in update()
> print("README CLI checks passed for missing metadata, sparse and populated Python configs, and a legacy config.")
> PY`
>
> </details>
</details>

[bin/update-readme.py](./bin/update-readme.py) now uses direct attribute access throughout. `load_config()` supplies `None` for missing README fields and preserves configured values. A missing title leaves the existing heading intact, and an empty mirror list clears the mirror section.

CLI checks passed with sparse, populated, and legacy configurations. The repository’s config template could not run because `cv2` is unavailable.
