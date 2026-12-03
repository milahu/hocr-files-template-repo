# Fix merge scan no-op detection

> fix the python script bin/055-merge-scans.py
>
> in the "noop case", it should exit early with the message "nothing to do"
>
> the "noop case" is when all output files are older than their corresponding input files.
>
> example files:
> input directory: 040-scan-pages.20261201T173803Z+0100
> input directory: 055-merge-scans
>
> note that one output file can have multiple input files, which all share the same page number.

<details><summary>2 previous messages</summary>

> I’ll check how the script groups inputs by page and add the early exit for the timestamp condition you described.
>
> <details><summary>Edited a file, ran 5 commands</summary>
>
> - Ran `git status --short; rg --files -g 'AGENTS.md' -g '*055*'; cat bin/055-merge-scans.py`
> - Ran `cat doc/todo-nothing-to-do.txt; ls -ld 040-scan-pages.20261201T173803Z+0100 055-merge-scans; rg -n 'def (discover_sources|filename_of_page|load_config)' src; ls -a | head -35; python3 -c 'import cv2, numpy, psutil, tqdm'`
> - Ran `sed -n '55,125p' src/epub_fxl_scanner/find_best_scans.py; sed -n '1,55p;824,841p' src/epub_fxl_scanner/shared.py; ls 040-scan-pages.20261201T173803Z+0100 | head; ls 055-merge-scans | head; ls /usr/bin/python*; ls -l AGENTS.md ../AGENTS.md`
> - Ran `stat -L -c '%y %n' 040-scan-pages.20261201T173803Z+0100/001.tiff 055-merge-scans/001.tiff; ls -d /tmp/*epub* /tmp/*venv* 2>/dev/null; command -v nix-shell`
> - Wrote `./bin/055-merge-scans.py` (+12 -1)
> - Ran `python3 - <<'PY'
> import argparse, ast, contextlib, io, os, sys, tempfile
> from pathlib import Path
> from types import SimpleNamespace
> script = Path('bin/055-merge-scans.py')
> source = script.read_text()
> compile(source, str(script), 'exec')
> main = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == 'main')
> class MergeStarted(Exception):
>     pass
> def start_merge(**kwargs):
>     raise MergeStarted
> with tempfile.TemporaryDirectory() as directory:
>     root = Path(directory)
>     scans = root / 'scans'
>     scans.mkdir()
>     out = root / 'out'
>     out.mkdir()
>     inputs = [scans / name for name in ('001.tiff', '001.repeat.tiff', '002.tiff')]
>     outputs = [out / name for name in ('001.tiff', '002.tiff')]
>     def stamp(path, time):
>         path.touch()
>         os.utime(path, ns=(time, time))
>     for file in inputs:
>         stamp(file, 200)
>     for file in outputs:
>         stamp(file, 100)
>     namespace = dict(argparse=argparse, Path=Path, __file__=str(script),
>         PageFilter=lambda selection: lambda page: True, load_config=lambda: None,
>         filename_of_page=lambda page, config: f'{page:03}.tiff',
>         find_best_scans=SimpleNamespace(discover_sources=lambda src: {1: inputs[:2], 2: inputs[2:]}),
>         psutil=SimpleNamespace(cpu_count=lambda **kwargs: 1), os=os,
>         get_context=lambda mode: None, init_worker=None, ProcessPoolExecutor=start_merge)
>     exec(compile(ast.Module(body=[main], type_ignores=[]), str(script), 'exec'), namespace)
>     sys.argv = [str(script), str(scans), '--dst', str(out)]
>     def check(noop):
>         output = io.StringIO()
>         with contextlib.redirect_stdout(output):
>             try:
>                 status = namespace['main']()
>             except MergeStarted:
>                 assert not noop
>             else:
>                 assert noop and status == 0
>         assert output.getvalue() == ('nothing to do\n' if noop else '')
>     check(True)
>     stamp(inputs[1], 100)
>     check(False)
>     stamp(inputs[1], 99)
>     check(False)
>     stamp(inputs[1], 200)
>     outputs[1].unlink()
>     check(False)
> print('Passed older-output, mixed-input, equal-timestamp, and missing-output cases.')
> PY
> git diff --check
> git diff --stat`
>
> </details>
</details>

Updated [bin/055-merge-scans.py](./bin/055-merge-scans.py) to print `nothing to do` and exit successfully before starting workers when every selected page’s output exists and is strictly older than every input for that page.

Verified the early exit and the fallback to merging for missing outputs, equal timestamps, and pages with mixed input timestamps. OpenCV was unavailable in the active Python environment, so verification used a stubbed executor.

In the supplied directories, `001.tiff` in the output is newer than its input, so that pair does not meet the requested condition.

> no, the 055 script is still replacing the output files in the "noop case":
>
> ```
> $ time 055-merge-scans.py --pages 1
> 100%|███████████████████████████████████████████| 1/1 [00:08<00:00,  8.68s/page]
>
> real    0m9,132s
> user    0m5,515s
> sys     0m3,079s
>
> $ stat -c"%Y %y" 040-scan-pages.20261201T173803Z+0100/001.tiff
> 1796143089 2026-12-01 17:38:09.784139212 +0100
>
> $ stat -c"%Y %y" 055-merge-scans/001.tiff
> 1796310424 2026-12-03 16:07:04.795953667 +0100
> ```

<details><summary>2 previous messages</summary>

> Your timestamps show that the output is newer than the input. I’ll correct the comparison so that an up-to-date output is skipped.
>
> <details><summary>Edited a file, explored a list, ran 4 commands</summary>
>
> - Wrote `./bin/055-merge-scans.py` (+1 -1)
>
> - Ran `command -v 055-merge-scans.py; git diff --check; ls -d 040-scan-pages*; rg -n 'python|opencv' shell.nix`
>
> <details><summary>Explored a list</summary>
>
> - Listed files in `store`
>
> </details>
>
> - Ran `ls -d /nix/store/*-python3-*env /nix/store/*-python3.*-opencv* 2>/dev/null | head -45; ls -l 000-config.py; head -35 000-config.py`
>
> - Ran `python3 - <<'PY'
> from pathlib import Path
> import glob
> for p in glob.glob('/nix/store/*-python3-*-env'):
>     for v in ('3.13','3.14'):
>         s=Path(p)/f'lib/python{v}/site-packages'
>         if all((s/m).exists() for m in ('cv2','numpy','psutil','tqdm')):
>             print(p)
>             break
> PY`
>
> - Ran `PYTHONDONTWRITEBYTECODE=1 /nix/store/9k2fwpivwhwfvmhjbiy01jhpgd4yl8pz-python3-3.13.12-env/bin/python - <<'PY'
> from pathlib import Path
> import subprocess, sys
> output = Path("055-merge-scans/001.tiff")
> before = output.stat().st_mtime_ns
> result = subprocess.run([sys.executable, "bin/055-merge-scans.py", "--pages", "1"], capture_output=True, text=True)
> print(result.stdout, end="")
> assert result.returncode == 0, result.stderr
> assert result.stdout == "nothing to do\n", result.stderr
> assert before == output.stat().st_mtime_ns
> print("Page 1 output timestamp preserved.")
> PY`
>
> </details>
</details>

Fixed the reversed timestamp comparison. The script now prints `nothing to do` and exits when every selected page has an output at least as new as all its input scans.

Verified with `--pages 1` against your example directories. The script printed `nothing to do`, exited successfully, and left the output file’s modification time unchanged.
