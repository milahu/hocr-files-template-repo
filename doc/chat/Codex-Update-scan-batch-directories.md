# Update scan batch directories

> modify the python script 040-scan-pages.py
>
> currently the 040 script writes the first batch of scanned images to the output directory 040-scan-pages, and all consecutive batches of scanned images are written to "040-scan-pages.tmp.{timestamp}". but the first batch should not be special. instead, the output directories of all batches should have the same path format.
>
> also the 040 script should no longer try to move the scanned images to the 040-scan-pages directory if the images are missing there. this task should be fully handled by the downstream/consumer script 045-find-best-scans.py, and the 040 script should focus on scanning only
>
> also the ".tmp" part in the current path format is misleading, maybe we should just remove the ".tmp" part.
>
> also instead of a unix timestamp, we should use a human-friendly datetime format like "%Y%m%dT%H%M%SZ%z" (to keep it compact) (second precision is still enough, because scanning one batch takes a few minutes)
>
> this change also affects the downstream/consumer script 045-find-best-scans.py, where we have to update the glob pattern for input directories

<details><summary>2 previous messages</summary>

> I’ll check how both scripts handle scan directories, then update the batch naming and verify that 045 can populate `040-scan-pages` from the first batch.
>
> <details><summary>Edited a file, ran 6 commands</summary>
>
> - Ran `git status --short; rg --files --hidden -g 'AGENTS.md' -g '*040*' -g '*045*' -g '! .git'; rg -n '040-scan-pages\.tmp|040-scan-pages' -g '*.py'`
> - Ran `ls AGENTS.md ../AGENTS.md 2>/dev/null
> rg -n 'tmp|time|output|move|rename|mkdir' 040-scan-pages.py
> cat 045-find-best-scans.py`
> - Ran `cat 040-scan-pages.py
> rg -n '045-find-best-scans' -g '!*.py' -g '!*.diff'
> head -75 060-rotate-crop.py`
> - Ran `python3 - <<'PY'
> from pathlib import Path
> p = Path("040-scan-pages.py")
> s = p.read_text()
> s = s.replace("import os\n", "").replace("import importlib.util\n", "").replace("import sys\n", "").replace("import shutil\n", "").replace("from pathlib import Path", "from datetime import datetime\nfrom pathlib import Path")
> s = s.replace("    get_page_num,\n", "").replace("\nkeep_tempfiles = True\n", "")
> s = s.replace('    script_dir = Path(__file__).resolve().parent\n    dst = Path(Path(__file__).stem)\n    # os.chdir(script_dir)\n\n', '')
> start = s.index('    dst.mkdir')
> end = s.index('    page_num_fmt', start)
> s = s[:start] + '''    timestamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%SZ%z")
>     batch = Path(f"{Path(__file__).stem}.{timestamp}")
>     batch.mkdir()
>     print(f"scanning to {batch}")
>
> ''' + s[end:]
> s = s.replace('tmp_batch /', 'batch /')
> s = s.replace('    args_file = dst / "scanimage-args.txt"\n    if not args_file.exists():\n        args_file.write_text(" ".join(shlex.quote(x) for x in cmd) + "\\n")', '    args_file = batch / "scanimage-args.txt"\n    args_file.write_text(shlex.join(cmd) + "\\n")')
> start = s.index('    added = 0')
> end = s.index('if __name__', start)
> s = s[:start] + '''    scanned_files = sorted(batch.glob(f"*.{config.scan_format}"))
>     print(f"scanned {len(scanned_files)} pages in {int(time.time() - t1)} seconds")
>
>     if scanned_files:
>         print("view scanned files:")
>         print(f"  {get_image_viewer_argstr(scanned_files, config)}")
>
>
> ''' + s[end:]
> p.write_text(s)
> PY
> rg -n 'scanimage-args' -g '*.py'`
> - Wrote `./045-find-best-scans.py` (+18 -6)
> - Ran `git diff --check; python3 -c 'import cv2, numpy, psutil, PIL, tqdm'`
> - Ran `python3 - <<'PY'
> import os, re, runpy, sys, types
> from pathlib import Path
> from tempfile import TemporaryDirectory
>
> root = Path.cwd()
> for name in ('040-scan-pages.py', '045-find-best-scans.py'):
>     compile((root / name).read_bytes(), name, 'exec')
> shared = types.ModuleType('_shared')
> shared.load_config = lambda: types.SimpleNamespace(
>     page_num_width=3, scan_format='tiff', scan_resolution=300, scan_mode='Gray',
>     scan_source='ADF', margined_scan_width_mm=100, margined_scan_height_mm=150,
> )
> shared.get_image_viewer_argstr = lambda files, config: str(files)
> sys.modules['_shared'] = shared
> for name in ('cv2', 'numpy', 'psutil', 'PIL', 'tqdm'):
>     sys.modules[name] = types.ModuleType(name)
> sys.modules['psutil'].cpu_count = lambda **kwargs: 1
> sys.modules['PIL'].Image = None
> class Progress:
>     def __init__(self, **kwargs): pass
>     def __enter__(self): return self
>     def __exit__(self, *args): pass
>     def update(self, n): pass
> sys.modules['tqdm'].tqdm = Progress
> class Executor(Progress):
>     def map(self, func, tasks): return map(func, tasks)
> with TemporaryDirectory() as tmp:
>     os.chdir(tmp)
>     scan = runpy.run_path(str(root / '040-scan-pages.py'))
>     def mock_scan(cmd):
>         pattern = next(arg.split('=', 1)[1] for arg in cmd if arg.startswith('--batch='))
>         Path(pattern % 1).write_bytes(b'new')
>         return types.SimpleNamespace(returncode=0)
>     scan['subprocess'].run = mock_scan
>     sys.argv = ['040-scan-pages.py', 'fake', '1']
>     scan['main']()
>     base = Path('040-scan-pages')
>     assert not base.exists()
>     batch, = Path('.').glob('040-scan-pages.*')
>     assert re.fullmatch(r'040-scan-pages\.\d{8}T\d{6}Z[+-]\d{4}', batch.name)
>     legacy = Path('040-scan-pages.tmp.123')
>     legacy.mkdir()
>     (legacy / '002.tiff').write_bytes(b'legacy')
>     unrelated = Path('040-scan-pages.backup')
>     unrelated.mkdir()
>     (unrelated / '003.tiff').touch()
>     best = runpy.run_path(str(root / '045-find-best-scans.py'))
>     assert set(best['discover_sources'](base)) == {1, 2}
>     namespace = best['main'].__globals__
>     namespace['ProcessPoolExecutor'] = Executor
>     namespace['score_image'] = lambda path: dict(
>         path=str(path), score=0, vertical_lines=0, speckles=0,
>         laplacian_variance=0, contrast_std=0,
>     )
>     sys.argv = ['045-find-best-scans.py']
>     best['main']()
>     for name, contents in [('001.tiff', b'new'), ('002.tiff', b'legacy')]:
>         assert (base / name).read_bytes() == contents
>         assert (Path('045-find-best-scans') / name).read_bytes() == contents
>     assert (batch / '001.tiff').is_file()
>     best['main']()
> os.chdir(root)
> PY
> git diff --check`
>
> </details>
</details>

[040-scan-pages.py](./040-scan-pages.py) now writes every batch, including the first, to a directory such as `040-scan-pages.20261129T143025Z+0100`. Each batch keeps its images and scanner arguments together.

[045-find-best-scans.py](./045-find-best-scans.py) discovers both the new batch names and legacy `.tmp` batches. It copies the selected scan into `040-scan-pages` when that page is missing and continues writing its regular output to `045-find-best-scans`.

A mocked pipeline run verified batch discovery, missing-page backfill, and a no-op rerun. Scanner hardware and OpenCV scoring were not tested.

> > [045-find-best-scans.py](./045-find-best-scans.py) discovers both the new batch names and legacy `.tmp` batches. It copies the selected scan into `040-scan-pages` when that page is missing and continues writing its regular output to `045-find-best-scans`.
>
> no.
>
> 1. the 045 script should not copy files to the 040-scan-pages directory. the 045-find-best-scans.py script should only modify the 045-find-best-scans directory. all files before the 045 script must be treated as read-only. all files after the 045 script must be assumed to not exist (because they will be created in the future, after the 045 script)
> 2. handling legacy filepaths with the old path format is okay, as long as all input files are treated as read-only

<details><summary>2 previous messages</summary>

> I’ll remove the backfill and keep both batch formats readable. I’ll also check that the output option can’t write into a scan input directory.
>
> <details><summary>Edited a file, ran 2 commands</summary>
>
> - Wrote `./045-find-best-scans.py` (+2 -14)
> - Ran `git diff --check; git diff -- 045-find-best-scans.py`
> - Wrote `./045-find-best-scans.py` (+6 -0)
> - Ran `python3 - <<'PY'
> import os, runpy, sys, types
> from pathlib import Path
> from tempfile import TemporaryDirectory
> script = Path('045-find-best-scans.py').resolve()
> for name in ('cv2', 'numpy', 'psutil', 'PIL', 'tqdm'):
>     sys.modules[name] = types.ModuleType(name)
> sys.modules['psutil'].cpu_count = lambda **kwargs: 1
> sys.modules['PIL'].Image = None
> class Progress:
>     def __init__(self, **kwargs): pass
>     def __enter__(self): return self
>     def __exit__(self, *args): pass
>     def update(self, n): pass
>     def map(self, func, tasks): return map(func, tasks)
> sys.modules['tqdm'].tqdm = Progress
> main = runpy.run_path(str(script))['main']
> main.__globals__['ProcessPoolExecutor'] = Progress
> main.__globals__['score_image'] = lambda path: dict(
>     path=str(path), score=0, vertical_lines=0, speckles=0,
>     laplacian_variance=0, contrast_std=0,
> )
> with TemporaryDirectory() as tmp:
>     os.chdir(tmp)
>     inputs = {}
>     for directory, name in [('040-scan-pages.20261129T143025Z+0100', '001.tiff'),
>                             ('040-scan-pages.tmp.123', '002.tiff')]:
>         path = Path(directory) / name
>         path.parent.mkdir()
>         path.write_text(name)
>         inputs[path] = path.stat().st_mtime_ns
>     sys.argv = [str(script)]
>     main()
>     assert not Path('040-scan-pages').exists()
>     assert set(Path('045-find-best-scans').glob('*.tiff')) == {
>         Path('045-find-best-scans') / path.name for path in inputs
>     }
>     assert all(path.stat().st_mtime_ns == mtime and path.read_text() == path.name
>                for path, mtime in inputs.items())
>     main()
>     sys.argv.append('045-find-best-scans')
>     try:
>         main()
>     except SystemExit as exc:
>         assert exc.code == 2
>     else:
>         raise AssertionError('accepted output directory as input')
> PY
> git diff --check`
>
> </details>
</details>

Removed the backfill from [045-find-best-scans.py](./045-find-best-scans.py). It reads `040-scan-pages`, timestamped batches, and legacy `.tmp` batches as inputs. It writes selected scans and its CSV report only to `045-find-best-scans`. The `--dst` override was removed.

A mocked run verified that both batch formats were processed, input contents and modification times were preserved, and `040-scan-pages` was never created.

> > The `--dst` override was removed.
>
> no, the "--dst DIR" CLI argument should be preserved. in the future, i want to generalize all scripts to have some common CLI arguments, and "--dst DIR" is one of them.
>
> Response annotation
>
> > The --dst override was removed.

<details><summary>2 previous messages</summary>

> I’ll restore `--dst DIR` and keep the check that rejects using an input directory as the destination.
>
> <details><summary>Edited a file, ran 2 commands</summary>
>
> - Wrote `./045-find-best-scans.py` (+5 -1)
> - Ran `python3 - <<'PY'
> import os, runpy, sys, types
> from pathlib import Path
> from tempfile import TemporaryDirectory
> script = Path('045-find-best-scans.py').resolve()
> for module in ('cv2', 'numpy', 'psutil', 'PIL', 'tqdm'):
>     sys.modules[module] = types.ModuleType(module)
> sys.modules['psutil'].cpu_count = lambda **kwargs: 1
> sys.modules['PIL'].Image = None
> class Worker:
>     def __init__(self, **kwargs): pass
>     def __enter__(self): return self
>     def __exit__(self, *args): pass
>     def update(self, n): pass
>     def map(self, func, tasks): return map(func, tasks)
> sys.modules['tqdm'].tqdm = Worker
> main = runpy.run_path(str(script))['main']
> main.__globals__.update(ProcessPoolExecutor=Worker, score_image=lambda path: dict(
>     path=str(path), score=0, vertical_lines=0, speckles=0,
>     laplacian_variance=0, contrast_std=0,
> ))
> with TemporaryDirectory() as directory:
>     os.chdir(directory)
>     batch = Path('040-scan-pages.20261129T143025Z+0100')
>     batch.mkdir()
>     page = batch / '001.tiff'
>     page.write_bytes(b'scan')
>     mtime = page.stat().st_mtime_ns
>     sys.argv = [str(script), '--dst', 'custom']
>     main()
>     assert (Path('custom') / page.name).read_bytes() == b'scan'
>     assert (Path('custom') / '045-find-best-scan.csv').is_file()
>     assert not Path('045-find-best-scans').exists()
>     assert not Path('040-scan-pages').exists()
>     assert page.stat().st_mtime_ns == mtime
>     sys.argv[-1] = str(batch)
>     try:
>         main()
>     except SystemExit as exc:
>         assert exc.code == 2
>     else:
>         raise AssertionError('accepted input batch as destination')
> PY
> git diff --check`
> - Wrote `./045-find-best-scans.py` (+1 -1)
> - Ran `git diff --check`
>
> </details>
</details>

Restored `--dst DIR` in [045-find-best-scans.py](./045-find-best-scans.py). The default is `045-find-best-scans`. :codex-annotation{index="1" id="5b89545e-df34-443a-95cd-09b215f4d096"}

A mocked run verified that the selected scan and CSV report went to the custom destination, the input scan stayed unchanged, and selecting its batch directory as the destination was rejected.
