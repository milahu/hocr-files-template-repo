# Add README config updater

> add a python script to update the file "readme.md" with values from the config file "config.py"
>
> readme.md has "magic comments" like
> ```php-template
> <!-- <h1-author-title-year> -->
>
> # TODO_BOOK_AUTHOR_NAME_YEAR
>
> <!-- </h1-author-title-year> -->
> ```
>
> or
> ```php-template
> <!-- <store-url> -->
>
> TODO_BOOK_STORE_URL
>
> <!-- </store-url> -->
> ```
>
> or
> ```php-template
> <!-- <description> -->
>
> TODO_BOOK_STORE_DESCRIPTION
>
> <!-- </description> -->
> ```
>
> where the lines inside the "magic comment XML tags" should be replaced with the new contents
>
> for example, with the current config.py, the description should be
>
> ```php-template
> <!-- <description> -->
>
> Kritik der Menschenrechte: Warum Universalismus und Globalisierung die Freiheit bedrohen
>
> Die Rhetorik der Menschenrechte
> ist im Zeichen von gegenwärtigen Debatten
> um Politische Korrektheit, Genderfragen und Transsexualismus
> sowie um Masseneinwanderung und kulturelle Aneignung
> wieder verstärkt auf dem Vormarsch.
> Doch läßt die Menschenrechtsideologie
> sich mit der kulturellen Vielfalt unter einen Hut bringen,
> oder muß sie sie zerstören?
>
> Alle diese Fragen, mit denen sich der öffentliche Diskurs ausgiebig beschäftigt,
> münden letztlich in eine simple Entscheidung.
>
> Entweder bleibt man dabei, daß die Grundbegriffe der Menschenrechtslehre
> ihrer Entstehungsgeschichte zum Trotz
> wahrhaft universelle Begriffe sind.
> Dies gilt es nun zu beweisen.
>
> Oder aber man gibt den Gedanken der Universalität auf,
> was das gesamte Modell zum Einsturz bringt:
> Wenn der Begriff der Menschenrechte ein rein westlicher ist,
> kann kein Zweifel bestehen,
> daß seine globale Verallgemeinerung eine Einmischung von außen darstellt,
> eine andere Art der Bekehrung und Beherrschung,
> eine Fortsetzung also des kolonialen Syndroms.
>
> - Author: Alain de Benoist
> - Translator: Silke Lührmann
> - Publisher: JUNGE FREIHEIT Verlag GmbH & Co. KG
> - Published: 2024-05-10
> - Edition: 1
> - Language: German
> - Extent: 132 pages
> - ISBN: 9783929886832
>
> <!-- </description> -->
> ```

<details><summary>2 previous messages</summary>

> I’ll check the config and README markers, then add the updater and verify its output against your example.
>
> <details><summary>Created a file, explored a file, a search, a list, ran 11 commands</summary>
>
> - Ran `git status --short; rg --files --hidden -g '!.git' -g 'AGENTS.md' -g '*.py' -g '*readme*'; cat config.py readme.md`
>
> - Ran `rg -n 'h1-author-title-year|mirrors-list|def load_config|cover_image|language_names|Alain de Benoist -' bin scripts src pyproject.toml
> ls -la
> python -c 'import cv2; print(cv2.__version__, hasattr(cv2,"IMWRITE_TIFF_COMPRESSION_ADOBE_DEFLATE"))'`
>
> - Ran `head -65 src/epub_fxl_scanner/shared.py
> cat shell.nix
> ls scripts
> rg -n 'front_cover_page|cover-image|torrent_magnet|torrent_name' bin/init-book-repo.sh scripts bin/100-hocr2epub.py
> command -v nix-shell
> for p in ../AGENTS.md ../../AGENTS.md /AGENTS.md; do if test -f "$p"; then cat "$p"; fi; done`
>
> - Ran `ls -d /nix/store/*-python*-opencv* /nix/store/*-python*-env 2>/dev/null | tail -35
> sed -n '65,120p' src/epub_fxl_scanner/shared.py
> head -35 bin/100-hocr2epub.py
> ls -l bin/_shared*`
>
> - Ran `ls -d /nix/store/*-python*-opencv* | grep -vE '\.drv$'
> ls -d /nix/store/*-python3.14-numpy* | grep -vE '\.drv$' | head
> ls -ld bin/100-hocr2epub.py
> rg -n 'book.*author|book.*year|BOOK_AUTHOR' bin/init-book-repo.sh`
>
> - Wrote `./bin/update-readme.py` (+81 -0)
>
> - Ran `chmod +x bin/update-readme.py
> ls -d /nix/store/*-python3-3.14.*/bin/python3.14 | tail -10
> find /nix/store/iz0h7xv7pj4s9rjb1rxy7kbvcyzxyi9w-python3.14-opencv-python-headless-4.13.0 -name cv2`
>
> - Ran `find /nix/store/w17cm653xfmirx6jk4l1fgkl7pn50a5h-python3.14-opencv-python-headless-4.13.0 /nix/store/10d89jlmvr2i0495iff5d5m8qvz1kmc0-python3.14-opencv-python-4.13.0 -name cv2
> ls -ld /nix/store/*-python3-3.14.7/bin/python3.14
> ls -l bin/update-readme.py`
>
> - Ran `ls -d /nix/store/*opencv* | grep -vE '\.drv$' | head -40
> ls -ld /nix/store/w17cm653xfmirx6jk4l1fgkl7pn50a5h-python3.14-opencv-python-headless-4.13.0/*`
>
> <details><summary>Explored a file, a search, a list</summary>
>
> - Searched for `*cv2*` in `c7w0wb7sndw409k4pfwy4d7g8xj33wpd-opencv4-python-4.14.0`
> - Listed files in `lib`
> - Read `/nix/store/c7w0wb7sndw409k4pfwy4d7g8xj33wpd-opencv4-python-4.14.0/nix-support/propagated-build-inputs`
>
> </details>
>
> - Ran `export PYTHONPATH=/nix/store/c7w0wb7sndw409k4pfwy4d7g8xj33wpd-opencv4-python-4.14.0/lib/python3.14/site-packages:/nix/store/dqlkbzknp8j79084x37a5ac6qfbyqjqs-python3.14-numpy-2.5.1/lib/python3.14/site-packages
> /nix/store/23g8013zdsd6vx95shri5z3d1brqpihj-python3-3.14.7/bin/python3.14 bin/update-readme.py && sha256sum readme.md && /nix/store/23g8013zdsd6vx95shri5z3d1brqpihj-python3-3.14.7/bin/python3.14 bin/update-readme.py && sha256sum readme.md
> git diff --check -- readme.md
> git diff -- readme.md`
>
> - Ran `export PYTHONPATH=/nix/store/c7w0wb7sndw409k4pfwy4d7g8xj33wpd-opencv4-python-4.14.0/lib/python3.14/site-packages:/nix/store/dqlkbzknp8j79084x37a5ac6qfbyqjqs-python3.14-numpy-2.5.1/lib/python3.14/site-packages
> export OPENBLAS_NUM_THREADS=1
> python --version
> for interpreter in python /nix/store/{b5bpi6zfajzzrwwpgba2q6li3nnya4bs-python3-3.14.7,zji4lk3rpyw1iihk6vs8lm8vrimp069l-python3-3.14.10}/bin/python3.14; do
>   "$interpreter" -c 'import cv2; print(cv2.__version__)' && "$interpreter" bin/update-readme.py && sha256sum readme.md && "$interpreter" bin/update-readme.py && sha256sum readme.md && break
> done
> git diff --check -- readme.md
> git diff --stat -- readme.md`
>
> - Ran `OPENBLAS_NUM_THREADS=1 PYTHONPATH=/nix/store/dqlkbzknp8j79084x37a5ac6qfbyqjqs-python3.14-numpy-2.5.1/lib/python3.14/site-packages python - <<'PY'
> import importlib.util
> import pathlib
> import runpy
> import sys
> spec = importlib.util.spec_from_file_location('cv2', '/nix/store/c7w0wb7sndw409k4pfwy4d7g8xj33wpd-opencv4-python-4.14.0/lib/python3.14/site-packages/cv2.cpython-314-x86_64-linux-gnu.so')
> cv2 = importlib.util.module_from_spec(spec)
> sys.modules['cv2'] = cv2
> spec.loader.exec_module(cv2)
> readme = pathlib.Path('readme.md')
> original = readme.read_text()
> runpy.run_path('bin/update-readme.py', run_name='__main__')
> updated = readme.read_text()
> runpy.run_path('bin/update-readme.py', run_name='__main__')
> assert readme.read_text() == updated
> assert original.split('<!-- <scans-section> -->')[1].split('<!-- </scans-section> -->')[0] == updated.split('<!-- <scans-section> -->')[1].split('<!-- </scans-section> -->')[0]
> description = updated.split('<!-- <description> -->\n\n')[1].split('\n\n<!-- </description> -->')[0]
> config = runpy.run_path('config.py')
> assert description == (
>     'Kritik der Menschenrechte: Warum Universalismus und Globalisierung die Freiheit bedrohen\n\n'
>     + config['description'].strip('\n')
>     + '\n\n- Author: Alain de Benoist\n- Translator: Silke Lührmann\n'
>     '- Publisher: JUNGE FREIHEIT Verlag GmbH & Co. KG\n- Published: 2024-05-10\n'
>     '- Edition: 1\n- Language: German\n- Extent: 132 pages\n- ISBN: 9783929886832'
> )
> print('Verified description, scans preservation, and idempotence.')
> PY
> git diff --check
> git diff --stat -- readme.md`
>
> </details>
</details>

Added [bin/update-readme.py](./bin/update-readme.py) and ran it against the current config. Run `python3 bin/update-readme.py` from the book directory to regenerate [readme.md](./readme.md).

The script updates the heading, store URL, description, cover image, and mirror list inside their magic comments. I verified that the description matches your example, the scans section is preserved, and a second run produces identical output.

> ok, but instead of `runpy.run_path("config.py")`, the script should use `epub_fxl_scanner.shared.load_config` like all other scripts:
>
> ```python
> import sys
>
> # also import files from parent dir
> sys.path.insert(0, f"{os.path.dirname(os.path.dirname(__file__))}/src")
>
> # prefer to import files from workdir
> sys.path.insert(0, f"{os.getcwd()}/src")
>
> from epub_fxl_scanner.shared import (
>     load_config,
> )
>
> config = load_config()
> # config.title = "Kritik der Menschenrechte"
> ```

<details><summary>2 previous messages</summary>

> I’ll switch the updater to the shared config loader and verify that it still generates the same README.
>
> <details><summary>Edited a file, explored 2 files, ran a command</summary>
>
> <details><summary>Explored 2 files</summary>
>
> - Read `./bin/update-readme.py`
> - Read `./src/epub_fxl_scanner/shared.py`
>
> </details>
>
> - Wrote `./bin/update-readme.py` (+11 -2)
>
> - Ran `OPENBLAS_NUM_THREADS=1 PYTHONPATH=/nix/store/dqlkbzknp8j79084x37a5ac6qfbyqjqs-python3.14-numpy-2.5.1/lib/python3.14/site-packages python -B - <<'PY'
> import importlib.util
> from pathlib import Path
> import runpy
> import sys
>
> spec = importlib.util.spec_from_file_location('cv2', '/nix/store/c7w0wb7sndw409k4pfwy4d7g8xj33wpd-opencv4-python-4.14.0/lib/python3.14/site-packages/cv2.cpython-314-x86_64-linux-gnu.so')
> cv2 = importlib.util.module_from_spec(spec)
> sys.modules['cv2'] = cv2
> spec.loader.exec_module(cv2)
>
> readme = Path('readme.md')
> original = readme.read_bytes()
> runpy.run_path(str(Path('bin/update-readme.py').resolve()), run_name='__main__')
> assert readme.read_bytes() == original
> print('Shared loader produced the same README.')
> PY
> git diff --check
> git status --short -- bin/update-readme.py readme.md`
>
> </details>
</details>

Updated [bin/update-readme.py](./bin/update-readme.py) to use `epub_fxl_scanner.shared.load_config()`, with the working directory’s `src` taking precedence. Verified that the shared loader produces byte-for-byte identical README output.

> for the ISBN number, it should render both variants to the readme, ISBN-10 and ISBN-13. config.isbn can be either an ISBN-13 number or an ISBN-10 number. the script should auto-detect the variant of config.isbn and generate the other variant, so it can render both variants to the readme. only if it is not possible to generate the other variant, the script should render only one variant to the readme. in the readme, the ISBN numbers should have a full item name, so either "ISBN-10" or "ISBN-13"

<details><summary>2 previous messages</summary>

> I’ll add ISBN conversion to the updater and verify both input formats, including an ISBN-13 with no ISBN-10 equivalent.
>
> <details><summary>Edited a file, explored a file, a search, ran 2 commands</summary>
>
> <details><summary>Explored a file, a search</summary>
>
> - Searched for `isbn|readme_sections` in `update-readme.py`
> - Read `./bin/update-readme.py`
>
> </details>
>
> - Ran `head -65 readme.md; git status --short -- readme.md bin/update-readme.py`
>
> - Wrote `./bin/update-readme.py` (+31 -1)
>
> - Ran `python -B - <<'PY'
> from pathlib import Path
> import runpy
>
> sections = runpy.run_path(str(Path('bin/update-readme.py').resolve()))['readme_sections']
> cases = [
>     (9783929886832, ['- ISBN-10: 3929886839', '- ISBN-13: 9783929886832']),
>     (3929886839, ['- ISBN-10: 3929886839', '- ISBN-13: 9783929886832']),
>     ('0-8044-2957-x', ['- ISBN-10: 080442957X', '- ISBN-13: 9780804429573']),
>     (9780804429573, ['- ISBN-10: 080442957X', '- ISBN-13: 9780804429573']),
>     (306406152, ['- ISBN-10: 0306406152', '- ISBN-13: 9780306406157']),
>     (9791090636071, ['- ISBN-13: 9791090636071']),
>     (9783929886833, ['- ISBN-13: 9783929886833']),
>     (None, []),
> ]
> for isbn, expected in cases:
>     description = sections({'title': 'Example', 'isbn': isbn})['description']
>     assert [line for line in description.splitlines() if line.startswith('- ISBN')] == expected, isbn
> print('All eight ISBN rendering cases passed.')
> PY
> git diff --check`
>
> </details>
</details>

Updated `bin/update-readme.py` to detect ISBN-10 or ISBN-13 input and render both variants when conversion is possible. If there’s no equivalent, it renders only the supplied variant under its full label.

For the current config, it generates:

- ISBN-10: 3929886839
- ISBN-13: 9783929886832

Verified both conversion directions, an ISBN-10 ending in `X`, and a `979` ISBN-13 with no ISBN-10 equivalent.
