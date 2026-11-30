# Fix single-directory scan merging

> fix the python script 055-merge-scans.py to make it work in the edge case where there is only one input directory like  `040-scan-pages.20261130T165908Z+0100`
>
> currently, in that edge case, the 055 script fails to process all images with error messages like
> `Page 253 failed: no usable scans: {'040-scan-pages.20261130T165908Z+0100/253.tiff': 'score_image() takes 1 positional argument but 2 were given'}`
>
> apparently, the current version of the script requires multiple input directories `040-scan-pages.*` to exist

<details><summary>4 previous messages</summary>

> I’ll trace how `055-merge-scans.py` handles a single scan directory and verify the fix with a one-directory run.
>
> <details><summary>Edited 2 files, explored a file, a list, ran 5 commands</summary>
>
> - Ran `git status --short && rg --files --hidden -g 'AGENTS.md' -g '*055*' -g '!**/.git/**' && rg -n 'score_image|no usable scans' -g '*.py'`
>
> <details><summary>Explored a file, a list</summary>
>
> - Read `./045-find-best-scans.py`
> - Listed files
>
> </details>
>
> - Ran `sed -n '1,120p' 045-find-best-scans.py; rg -n 'def load_config|def filename_of_page' _shared*; ls -d 040-scan-pages*/; python3 -c 'import cv2, numpy, tqdm, psutil; import _shared'; find .agents -maxdepth 2 -type f`
>
> - Wrote `./045-find-best-scans.py` (+14 -7)
>
> - Wrote `./055-merge-scans.py` (+1 -1)
>
> - Ran `ls -d .venv /tmp/*venv* /opt/* 2>/dev/null; command -v nix; /usr/bin/python3 -c 'import cv2'; sed -n '1,65p' _shared.py; rg -n '^(import|from) ' 060-rotate-crop.py 065-remove-page-borders.py 075-level.py _shared.py`
>
> - Ran `find /nix/store -maxdepth 1 \( -iname '*opencv*' -o -iname '*python3*with-packages*' \) | head -45; sed -n '824,839p' _shared.py; rg -n 'def content_angle|config\.' 055-merge-scans.py`
>
> - Ran `python3 --version
> ls -d /nix/store/*-python3.13-{numpy,pillow,psutil,tqdm,opencv-python}-*/lib/python3.13/site-packages
> sed -n '690,711p' 055-merge-scans.py
> git diff --check`
>
> </details>
>
> The failure comes from a mismatch between the merge and ranking scripts. I fixed the scoring call and added the per-column streak data the merge expects. I’ll now check that the CLI discovers a lone timestamped directory and renders its pages.
>
> <details><summary>Explored a file, 2 searches, ran 12 commands</summary>
>
> - Ran `python3 - <<'PY'
> import glob, os, subprocess, sys, tempfile
> from pathlib import Path
> repo = Path.cwd()
> packages = []
> for name in ('opencv-python-headless', 'numpy', 'pillow', 'psutil', 'tqdm'):
>     packages.append(sorted(glob.glob(f'/nix/store/*-python3.14-{name}-[0-9]*/lib/python3.14/site-packages'))[-1])
> env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(repo), *packages]), PYTHONDONTWRITEBYTECODE='1')
> with tempfile.TemporaryDirectory() as directory:
>     root = Path(directory)
>     (root / '000-config.py').write_text("""
> scan_top_edge = "top"
> scan_resolution = 254
> unbinded_page_width_mm = 32
> page_height_mm = 48
> page_width_px = 320
> page_height_px = 480
> deskew_fix_page_size_keep_small_pages = True
> do_level = False
> scan_format = "tiff"
> page_num_width = 3
> cv2_imwrite_params = []
> """)
>     def run(*args):
>         subprocess.run([sys.executable, *args], env=env, cwd=root, check=True)
>     run('-c', """
> import cv2, numpy as np, importlib
> from pathlib import Path
> batch = Path('040-scan-pages.20261130T165908Z+0100')
> batch.mkdir()
> rank = importlib.import_module('045-find-best-scans')
> for page in (253, 254):
>     gray = np.full((480, 320), 255, np.uint8)
>     for row in range(60, 420, 24):
>         cv2.putText(gray, f'Page {page} sample text', (20, row), cv2.FONT_HERSHEY_SIMPLEX, .55, 20, 1)
>     if page == 254:
>         gray[:, 150] = 160
>         assert rank.vertical_line_strength(gray).argmax() == 150
>     path = batch / f'{page}.tiff'
>     assert cv2.imwrite(str(path), gray)
>     assert rank.score_image(path) == rank.score_image(path, gray=gray)
> """)
>     run(str(repo / '055-merge-scans.py'), '--debug')
>     run('-c', """
> import cv2, json
> from pathlib import Path
> for page in (253, 254):
>     output = Path('055-merge-scans')
>     assert cv2.imread(str(output / f'{page}.tiff')).shape[:2] == (480, 320)
>     report = json.loads((output / 'debug' / str(page) / 'registration.json').read_text())
>     assert len(report['sources']) == 1 and not report['rejected']
> """)
>     print('Both pages rendered from the single timestamped scan directory.')
> PY`
>
> - Ran `ls /nix/store/10d89jlmvr2i0495iff5d5m8qvz1kmc0-python3.14-opencv-python-4.13.0/lib/python3.14/site-packages
> ls /nix/store/*-python3-3.13.*/bin/python3.13 | tail -3
> ls /nix/store/q8k9vda4jibd196psdmcbdbr4c9asyaa-python3.13-opencv-python-headless-4.13.0/lib/python3.13/site-packages
> ls /nix/store/*-python3.14-opencv-python-headless-*/lib/python3.14/site-packages`
>
> - Ran `find /nix/store/gr9mxapvqlj50arjwbahi3bq9xs9bgkw-opencv4-python-4.14.0 -name '*cv2*'
> for package in /nix/store/*-opencv-4.13.0; do find "$package" -name 'cv2*.so' 2>/dev/null; done`
>
> - Ran `python3 - <<'PY'
> import glob, os, subprocess, sys, tempfile
> from pathlib import Path
> repo = Path.cwd()
> base = '/nix/store/gr9mxapvqlj50arjwbahi3bq9xs9bgkw-opencv4-python-4.14.0/lib/python3.14/site-packages'
> deps = [sorted(glob.glob(f'/nix/store/*-python3.14-{name}-[0-9]*/lib/python3.14/site-packages'))[-1] for name in ('numpy', 'pillow', 'psutil', 'tqdm')]
> env = dict(os.environ, PYTHONPATH=os.pathsep.join([base, *deps, str(repo)]), PYTHONDONTWRITEBYTECODE='1')
> with tempfile.TemporaryDirectory() as directory:
>     (Path(directory) / '000-config.py').write_text("""
> scan_top_edge = "top"
> scan_resolution = 254
> unbinded_page_width_mm = 32
> page_height_mm = 48
> page_width_px = 320
> page_height_px = 480
> deskew_fix_page_size_keep_small_pages = True
> do_level = False
> scan_format = "tiff"
> page_num_width = 3
> cv2_imwrite_params = []
> """)
>     def run(*args):
>         subprocess.run([sys.executable, *args], env=env, cwd=directory, check=True)
>     run('-c', """
> import cv2, numpy as np, importlib
> from pathlib import Path
> batch = Path('040-scan-pages.20261130T165908Z+0100')
> batch.mkdir()
> rank = importlib.import_module('045-find-best-scans')
> for page in (253, 254):
>     gray = np.full((480, 320), 255, np.uint8)
>     for row in range(60, 420, 24):
>         cv2.putText(gray, 'Sample page text', (20, row), cv2.FONT_HERSHEY_SIMPLEX, .55, 20, 1)
>     if page == 254:
>         gray[:, 150] = 160
>         assert rank.vertical_line_strength(gray).argmax() == 150
>     path = batch / f'{page}.tiff'
>     assert cv2.imwrite(str(path), gray)
>     assert rank.score_image(path) == rank.score_image(path, gray=gray)
> """)
>     run(str(repo / '055-merge-scans.py'), '--debug')
>     run('-c', """
> import cv2, json
> from pathlib import Path
> for page in (253, 254):
>     output = Path('055-merge-scans')
>     assert cv2.imread(str(output / f'{page}.tiff')).shape[:2] == (480, 320)
>     report = json.loads((output / 'debug' / str(page) / 'registration.json').read_text())
>     assert len(report['sources']) == 1 and not report['rejected']
> """)
> PY
> git diff --check`
>
> - Ran `set -e
> repo=$PWD
> testdir=$(mktemp -d)
> export PYTHONDONTWRITEBYTECODE=1
> export PYTHONPATH="/nix/store/4ig2x977z969znx90vq6pixw6i6zj3sx-opencv-4.13.0/lib/python3.14/site-packages/cv2/python-3.14:$repo"
> for pkg in /nix/store/*-python3.14-{numpy,pillow,psutil,tqdm}-[0-9]*/lib/python3.14/site-packages; do export PYTHONPATH="$PYTHONPATH:$pkg"; done
> cd "$testdir"
> cat > 000-config.py <<'PY'
> scan_top_edge = "top"
> scan_resolution = 254
> unbinded_page_width_mm = 32
> page_height_mm = 48
> page_width_px = 320
> page_height_px = 480
> deskew_fix_page_size_keep_small_pages = True
> do_level = False
> scan_format = "tiff"
> page_num_width = 3
> cv2_imwrite_params = []
> PY
> python3 - <<'PY'
> import cv2, numpy as np, importlib
> from pathlib import Path
> rank = importlib.import_module('045-find-best-scans')
> batch = Path('040-scan-pages.20261130T165908Z+0100')
> batch.mkdir()
> for page in (253, 254):
>     gray = np.full((480, 320), 255, np.uint8)
>     cv2.putText(gray, 'Sample page text', (20, 60), cv2.FONT_HERSHEY_SIMPLEX, .55, 20, 1)
>     if page == 254:
>         gray[:, 150] = 160
>         assert rank.vertical_line_strength(gray).argmax() == 150
>     path = batch / f'{page}.tiff'
>     assert cv2.imwrite(str(path), gray)
>     assert rank.score_image(path) == rank.score_image(path, gray=gray)
> PY
> python3 "$repo/055-merge-scans.py" --debug
> python3 - <<'PY'
> import cv2, json
> from pathlib import Path
> for page in (253, 254):
>     output = Path('055-merge-scans')
>     assert cv2.imread(str(output / f'{page}.tiff')).shape[:2] == (480, 320)
>     report = json.loads((output / 'debug' / str(page) / 'registration.json').read_text())
>     assert len(report['sources']) == 1 and not report['rejected']
> PY
> git -C "$repo" diff --check`
>
> - Ran `set -e
> repo=$PWD
> cd "$(ls -td /tmp/tmp.* | head -1)"
> export PYTHONDONTWRITEBYTECODE=1
> export PYTHONPATH="/nix/store/4ig2x977z969znx90vq6pixw6i6zj3sx-opencv-4.13.0/lib/python3.14/site-packages/cv2/python-3.14:$repo"
> for pkg in /nix/store/*-python3.14-{numpy-2.4.2,pillow-12.1.1,psutil-7.2.2,tqdm-4.67.1}/lib/python3.14/site-packages; do export PYTHONPATH="$PYTHONPATH:$pkg"; done
> python3 - <<'PY'
> import cv2, numpy as np, importlib
> from pathlib import Path
> rank = importlib.import_module('045-find-best-scans')
> batch = Path('040-scan-pages.20261130T165908Z+0100')
> batch.mkdir(exist_ok=True)
> for page in (253, 254):
>     gray = np.full((480, 320), 255, np.uint8)
>     cv2.putText(gray, 'Sample page text', (20, 60), cv2.FONT_HERSHEY_SIMPLEX, .55, 20, 1)
>     if page == 254:
>         gray[:, 150] = 160
>         assert rank.vertical_line_strength(gray).argmax() == 150
>     path = batch / f'{page}.tiff'
>     assert cv2.imwrite(str(path), gray)
>     assert rank.score_image(path) == rank.score_image(path, gray=gray)
> PY
> python3 "$repo/055-merge-scans.py" --debug
> python3 - <<'PY'
> import cv2, json
> from pathlib import Path
> for page in (253, 254):
>     output = Path('055-merge-scans')
>     assert cv2.imread(str(output / f'{page}.tiff')).shape[:2] == (480, 320)
>     report = json.loads((output / 'debug' / str(page) / 'registration.json').read_text())
>     assert len(report['sources']) == 1 and not report['rejected']
> PY
> git -C "$repo" diff --check`
>
> - Ran `ls -d /nix/store/*-python3.14-{numpy,pillow,psutil,tqdm}-*/lib/python3.14/site-packages | sed -E 's@/lib/.*@@'`
>
> - Ran `set -e
> repo=$PWD
> testdir=$(mktemp -d)
> cd "$testdir"
> export PYTHONDONTWRITEBYTECODE=1
> export PYTHONPATH="/nix/store/79n1vcygvykxqix63ya412h98v08jjsd-opencv-4.13.0/lib/python3.13/site-packages/cv2/python-3.13:$repo"
> for pkg in /nix/store/*-python3.13-{numpy-2.3.5,pillow-12.1.1,psutil-7.1.3,tqdm-4.67.1}/lib/python3.13/site-packages; do export PYTHONPATH="$PYTHONPATH:$pkg"; done
> py=/nix/store/z2hrkj6a6vcbyf90924x2chhmlgwqmpq-python3-3.13.12/bin/python3.13
> "$py" - <<'PY'
> import cv2, numpy as np, importlib
> from pathlib import Path
> Path('000-config.py').write_text("""
> scan_top_edge = "top"
> scan_resolution = 254
> unbinded_page_width_mm = 32
> page_height_mm = 48
> page_width_px = 320
> page_height_px = 480
> deskew_fix_page_size_keep_small_pages = True
> do_level = False
> scan_format = "tiff"
> page_num_width = 3
> cv2_imwrite_params = []
> """)
> rank = importlib.import_module('045-find-best-scans')
> batch = Path('040-scan-pages.20261130T165908Z+0100')
> batch.mkdir()
> for page in (253, 254):
>     gray = np.full((480, 320), 255, np.uint8)
>     cv2.putText(gray, 'Sample page text', (20, 60), cv2.FONT_HERSHEY_SIMPLEX, .55, 20, 1)
>     if page == 254:
>         gray[:, 150] = 160
>         assert rank.vertical_line_strength(gray).argmax() == 150
>     path = batch / f'{page}.tiff'
>     assert cv2.imwrite(str(path), gray)
>     assert rank.score_image(path) == rank.score_image(path, gray=gray)
> PY
> "$py" "$repo/055-merge-scans.py" --debug
> "$py" - <<'PY'
> import cv2, json
> from pathlib import Path
> for page in (253, 254):
>     output = Path('055-merge-scans')
>     assert cv2.imread(str(output / f'{page}.tiff')).shape[:2] == (480, 320)
>     report = json.loads((output / 'debug' / str(page) / 'registration.json').read_text())
>     assert len(report['sources']) == 1 and not report['rejected']
> PY
> git -C "$repo" diff --check`
>
> - Ran `for pkg in /nix/store/*-python3.14-numpy-2.5.1/lib/python3.14/site-packages; do PYTHONPATH="$pkg:/nix/store/4ig2x977z969znx90vq6pixw6i6zj3sx-opencv-4.13.0/lib/python3.14/site-packages/cv2/python-3.14" python3 -c 'import cv2,numpy; print(cv2.__version__,numpy.__version__)'; done
> git diff --check`
>
> - Ran `set -e
> repo=$PWD
> cd "$(mktemp -d)"
> export PYTHONDONTWRITEBYTECODE=1
> export PYTHONPATH="/nix/store/4ig2x977z969znx90vq6pixw6i6zj3sx-opencv-4.13.0/lib/python3.14/site-packages/cv2/python-3.14:$repo"
> for pkg in /nix/store/*-python3.14-{numpy-2.5.1,pillow-12.2.0,psutil-7.2.2,tqdm-4.68.4}/lib/python3.14/site-packages; do export PYTHONPATH="$PYTHONPATH:$pkg"; done
> python3 - <<'PY'
> import cv2, numpy as np, importlib
> from pathlib import Path
> Path('000-config.py').write_text("""
> scan_top_edge = "top"
> scan_resolution = 254
> unbinded_page_width_mm = 32
> page_height_mm = 48
> page_width_px = 320
> page_height_px = 480
> deskew_fix_page_size_keep_small_pages = True
> do_level = False
> scan_format = "tiff"
> page_num_width = 3
> cv2_imwrite_params = []
> """)
> rank = importlib.import_module('045-find-best-scans')
> batch = Path('040-scan-pages.20261130T165908Z+0100')
> batch.mkdir()
> for page in (253, 254):
>     gray = np.full((480, 320), 255, np.uint8)
>     cv2.putText(gray, 'Sample page text', (20, 60), cv2.FONT_HERSHEY_SIMPLEX, .55, 20, 1)
>     if page == 254:
>         gray[:, 150] = 160
>         assert rank.vertical_line_strength(gray).argmax() == 150
>     path = batch / f'{page}.tiff'
>     assert cv2.imwrite(str(path), gray)
>     assert rank.score_image(path) == rank.score_image(path, gray=gray)
> PY
> python3 "$repo/055-merge-scans.py" --debug
> test -s 055-merge-scans/253.tiff
> test -s 055-merge-scans/254.tiff
> git -C "$repo" diff --check`
>
> - Ran `sed -n '65,145p' _shared.py
> ls -td /tmp/tmp.* | head -4`
>
> <details><summary>Explored 2 files, 2 searches</summary>
>
> - Read `./_shared.py`
> - Read `./_shared.py`
> - Searched for `config\.`
> - Searched for `^(num_pages|scan_resolution|page_width_mm|page_height_mm|do_crop|scan_format)` in `000-config.py`
>
> </details>
>
> - Ran `set -e
> repo=$PWD
> cd /tmp/tmp.MgdMGGyFfu
> test -f 040-scan-pages.20261130T165908Z+0100/253.tiff
> cp "$repo/000-config.py" 000-config.py
> cat >> 000-config.py <<'PY'
>
> scan_top_edge = "top"
> scan_resolution = 254
> unbinded_page_width_mm = page_width_mm = 32
> page_height_mm = 48
> deskew_fix_page_size_keep_small_pages = True
> do_crop = do_level = False
> PY
> export PYTHONDONTWRITEBYTECODE=1
> export PYTHONPATH="/nix/store/4ig2x977z969znx90vq6pixw6i6zj3sx-opencv-4.13.0/lib/python3.14/site-packages/cv2/python-3.14:$repo"
> for pkg in /nix/store/*-python3.14-{numpy-2.5.1,pillow-12.2.0,psutil-7.2.2,tqdm-4.68.4}/lib/python3.14/site-packages; do export PYTHONPATH="$PYTHONPATH:$pkg"; done
> python3 "$repo/055-merge-scans.py" --debug
> test -s 055-merge-scans/253.tiff
> test -s 055-merge-scans/254.tiff
> git -C "$repo" diff --check`
>
> </details>
</details>

Fixed `055-merge-scans.py` so it can process a single timestamped scan directory. The failure came from a mismatch with `045-find-best-scans.py`. The merge script now passes the prepared grayscale image through the corrected scoring API and gets the per-column streak data it needs.

Verified that the CLI automatically discovered `040-scan-pages.20261130T165908Z+0100` and rendered both synthetic test pages, including one with a scanner streak. `git diff --check` passed.
